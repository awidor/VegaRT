#pragma once
#include "nemo.cuh"
#if defined(VEGART_NEMO_Q8_TRACE) || defined(VEGART_NEMO_MX_TRACE)
#include "../tests/nemo_q8_trace.cuh"
#endif

namespace nemo {
// Bit-identical decode kernel choices for the calling thread's current step
// (`vegart_nemo_forward_profile` bit 2): narrow one-row Q8 waves and wider
// vocabulary head tiles. Every output keeps its lanes and summation order.
inline thread_local bool decode_tiles = false;
// Profile bit 3: up to 16 rows, a mixing RMS norm also packs its output for
// the next dense projection (`norm_packed`). Any other norm drops the pack.
inline thread_local bool fused_pack = false;
// Signed Q8 activations scaled independently per group of 32. MXFP4 pairs are
// low-nibble first, so transpose only the activation bytes for the two dot4s.
struct Group32 {
    int4 lo, hi;
};
struct Act {
    Group32 *q;
    float *scale;
};
__global__ void quantize(Act a, const float *x, bool paired) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = i >> 5, l = i & 31;
    float v = x[i], d = subwave32_max(fabsf(v)) * (1.f / 127.f);
    if (!l)
        a.scale[b] = d;
    int col = paired ? ((l & 24) + (l & 1) * 4 + ((l & 7) >> 1)) : l;
    reinterpret_cast<int8_t *>(a.q)[b * 32 + col] = d == 0 ? 0 : int(rintf(v / d));
}
struct Prepacked {
    int count = 0;
    Act a{};
};
inline thread_local Prepacked prepacked;
inline void drop_prepacked() { prepacked_x = nullptr; }
// Mixing H-wide RMS norm into `dst`, packed into `area` for the next dense call.
inline void norm_packed(Stream s, int n, float *dst, const float *x, Matrix gain, const float *read, float *area) {
    int count = n * H;
    Act a{reinterpret_cast<Group32 *>(area), area + count / 4};
    normalize<H, 1024, true, false, true><<<n, 1024, 0, s>>>(dst, x, gain.f(), gain.cols, nullptr, read, H,
                                                             reinterpret_cast<int8_t *>(a.q), a.scale);
    prepacked = {count, a};
    prepacked_x = dst;
}
inline Act pack(Stream s, float *work, const float *x, int count, bool paired) {
    Act a{reinterpret_cast<Group32 *>(work), work + count / 4};
    quantize<<<count / 256, 256, 0, s>>>(a, x, paired);
    return a;
}
// One 32-value block per eight lanes. Keep the same divisor and rounding
// as quantize; paired MXFP4 activations never go through this path.
__global__ void pack4(Act a, const float4 *input) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float4 v = input[i];
    float d = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    d = fmaxf(d, vegart::vega_ds_swizzle_f32<0x101F>(d));
    d = fmaxf(d, vegart::vega_ds_swizzle_f32<0x081F>(d));
    d = fmaxf(d, vegart::vega_ds_swizzle_f32<0x041F>(d)) * (1.f / 127.f);
    if (!(i & 7))
        a.scale[i / 8] = d;
    auto byte = [&](float x) { return d == 0 ? 0u : unsigned(int(rintf(x / d))) & 255u; };
    reinterpret_cast<unsigned *>(a.q)[i] =
        byte(v.x) | (byte(v.y) << 8) | (byte(v.z) << 16) | (byte(v.w) << 24);
}

inline Act vector_pack(Stream s, float *work, const float *x, int count) {
    Act a{reinterpret_cast<Group32 *>(work), work + count / 4};
    pack4<<<count / 256, 64, 0, s>>>(a, reinterpret_cast<const float4 *>(x));
    return a;
}

__device__ __forceinline__ int dot32(Group32 q, Group32 x) {
    int v = vega_sdot4(q.lo.x, x.lo.x, 0);
    v = vega_sdot4(q.lo.y, x.lo.y, v);
    v = vega_sdot4(q.lo.z, x.lo.z, v);
    v = vega_sdot4(q.lo.w, x.lo.w, v);
    v = vega_sdot4(q.hi.x, x.hi.x, v);
    v = vega_sdot4(q.hi.y, x.hi.y, v);
    v = vega_sdot4(q.hi.z, x.hi.z, v);
    return vega_sdot4(q.hi.w, x.hi.w, v);
}
// All reductions follow the same XOR tree, even when the first levels are
// folded into registers instead of exchanged between lanes.
template <int lanes> __device__ __forceinline__ float reduce(float x) {
    if constexpr (lanes == 64)
        return wave64_sum(x);
    if constexpr (lanes == 32)
        return vegart::subwave32_sum(x);
    if constexpr (lanes == 16)
        x += vegart::vega_ds_swizzle_f32<0x201F>(x);
    x += vegart::vega_ds_swizzle_f32<0x101F>(x);
    x += vegart::vega_ds_swizzle_f32<0x081F>(x);
    return x + vegart::vega_ds_swizzle_f32<0x041F>(x);
}

// Consecutive parts represent the lanes at offsets 0, lanes, 2 * lanes,
// ... in the original wave. Finish its outer XOR steps before exchanging
// values within a subwave. The adds must not fuse into the preceding FMA.
template <int lanes, int parts>
__device__ __forceinline__ float folded_sum(float (&x)[parts]) {
    static_assert((parts & (parts - 1)) == 0 && lanes * parts <= 64);
#pragma unroll
    for (int step = parts / 2; step; step /= 2) {
#pragma unroll
        for (int i = 0; i < step; ++i)
            x[i] = vegart::vega_fadd_rn(x[i], x[i + step]);
    }
    return reduce<lanes>(x[0]);
}

// A projection bundle shares one packed input. Each CTA uses only one of its
// matrices; the original row-major weights and trailing scale planes stay put.
struct Projection {
    float *out;
    Matrix w;
};
template <int N> struct Bundle {
    Projection ops[N];
};
// A single row needs no cross-token tile. Keep address arithmetic in
// pointer width and one streaming wave per output, including wide FFNs.
template <bool activate, int threads = 256>
__global__ void __launch_bounds__(threads) matvec(float *out, Matrix w, Act a) {
    int row = blockIdx.x * (threads / 64) + threadIdx.x / 64, lane = threadIdx.x & 63;
    int blocks = w.cols / 32;
    size_t base = size_t(row) * blocks;
    const auto *scales = reinterpret_cast<const __half *>(w.data + size_t(w.rows) * blocks * 32);
    float sum = 0;
#pragma unroll 8
    for (int j = lane; j < blocks; j += 64) {
        size_t k = base + j;
        auto q = reinterpret_cast<const Group32 *>(w.data)[k];
        float d = __half2float(scales[k]);
        sum += float(dot32(q, a.q[j])) * (d * a.scale[j]);
    }
    sum = wave64_sum(sum);
    if (!lane)
        out[row] = activate ? relu2(sum) : sum;
}
template <int tokens, int lanes, int cols = 0, int threads = 256, int rows = 2,
          int unroll = 1, bool striped = false, int N>
__global__ void __launch_bounds__(threads, 1)
    dense_tile(Bundle<N> bundle, Act a, int n, bool activate) {
    constexpr int groups = threads / lanes;
    constexpr int parts = (cols == 768 ? 32 : 64) / lanes;
    // A stripe revisits a small range of weights across token tiles
    // before advancing in z. Each output still has a single writer.
    int block = blockIdx.x;
    if constexpr (striped)
        block += blockIdx.z * gridDim.x;
    int row = block * (groups * rows) + threadIdx.x / lanes;
    int lane = threadIdx.x % lanes, first = blockIdx.y * tokens;
    Projection op = bundle.ops[0];
#pragma unroll
    for (int i = 1; i < N; ++i) {
        if (row >= op.w.rows) {
            row -= op.w.rows;
            op = bundle.ops[i];
        }
    }
    const auto *q = reinterpret_cast<const Group32 *>(op.w.data);
    const auto *d = reinterpret_cast<const __half *>(op.w.data + op.w.rows * op.w.cols);
    int blocks = cols ? cols / 32 : op.w.cols / 32;
    float sum[rows][tokens][parts] = {};
    // Keep the 64-block stride even for narrow subwaves. Each original
    // lane accumulates exactly the same sequence of scaled integer dots.
#pragma unroll
    for (int part = 0; part < parts; ++part) {
#pragma unroll unroll
        for (int j = lane + part * lanes; j < blocks; j += 64) {
            Group32 weights[rows];
            float scales[rows];
#pragma unroll
            for (int r = 0; r < rows; ++r) {
                int k = (row + r * groups) * blocks + j;
                weights[r] = q[k];
                scales[r] = __half2float(d[k]);
            }
#pragma unroll
            for (int i = 0; i < tokens; ++i) {
                int k = min(first + i, n - 1) * blocks + j;
                Group32 x = a.q[k];
                float scale = a.scale[k];
#pragma unroll
                for (int r = 0; r < rows; ++r)
                    sum[r][i][part] = fmaf(float(dot32(weights[r], x)), scales[r] * scale, sum[r][i][part]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < rows; ++r) {
#pragma unroll
        for (int i = 0; i < tokens; ++i) {
            float v = folded_sum<lanes>(sum[r][i]);
            if (!lane && first + i < n)
                op.out[(first + i) * op.w.rows + row + r * groups] = activate ? relu2(v) : v;
        }
    }
}
// Dense Q8 tiles with their activations in LDS. A workgroup copies a few
// tokens once and then walks many output rows, so only the weights stream
// through the vector caches. Each lane keeps the accumulation order of
// dense_tile, hence every output bit matches.
// The activations do not change while a workgroup walks its output rows, so
// the compiler would move every LDS load, or at least its address, out of
// that loop and exhaust the register file. An opaque index keeps both local.
__device__ __forceinline__ int local_index(int i) {
    __asm__ volatile("" : "+v"(i));
    return i;
}

template <int tokens, int lanes, int cols, int threads, int rows, int steps, int N>
__global__ void __launch_bounds__(threads, 1)
    dense_shared(Bundle<N> bundle, Act a, int n, bool activate) {
    constexpr int blocks = cols / 32, groups = threads / lanes, per_step = groups * rows;
    constexpr int parts = 64 / lanes, live = lanes == 64 ? 4 : 4 / rows;
    // Consecutive lanes read consecutive 16-byte slots in distinct banks. Both
    // halves of a token stay within the offset range of one paired load.
    __shared__ int4 x[2 * tokens * blocks];
    __shared__ float scale[tokens * blocks];
    int first = blockIdx.x * tokens;
    for (int i = threadIdx.x; i < tokens * blocks; i += threads) {
        int k = min(first + i / blocks, n - 1) * blocks + i % blocks;
        const auto *src = reinterpret_cast<const int4 *>(a.q + k);
        int slot = (i / blocks) * blocks + i;
        x[slot] = src[0];
        x[slot + blocks] = src[1];
        scale[i] = a.scale[k];
    }
    __syncthreads();
    int lane = threadIdx.x % lanes;
    for (int step = 0; step < steps; ++step) {
        int row = (blockIdx.y * steps + step) * per_step + threadIdx.x / lanes;
        Projection op = bundle.ops[0];
#pragma unroll
        for (int i = 1; i < N; ++i) {
            if (row >= op.w.rows) {
                row -= op.w.rows;
                op = bundle.ops[i];
            }
        }
        const auto *q = reinterpret_cast<const Group32 *>(op.w.data);
        const auto *d = reinterpret_cast<const __half *>(op.w.data + op.w.rows * cols);
        float sum[rows][tokens][parts] = {};
#pragma unroll
        for (int part = 0; part < parts; ++part) {
// A real loop, as in dense_tile. Unrolled block steps would be
            // interleaved and keep several sets of operands live.
#pragma unroll 1
            for (int j = lane + part * lanes; j < blocks; j += 64) {
                Group32 weights[rows];
                float scales[rows];
#pragma unroll
                for (int r = 0; r < rows; ++r) {
                    int k = (row + r * groups) * blocks + j;
                    weights[r] = q[k];
                    scales[r] = __half2float(d[k]);
                }
#pragma unroll
                for (int i = 0; i < tokens; ++i) {
                    // Limit how many loaded tokens are live at once.
                    if (i && i % live == 0)
                        __builtin_amdgcn_sched_barrier(0);
                    int k = local_index(2 * i * blocks + j);
                    Group32 v{x[k], x[k + blocks]};
                    float s = scale[i * blocks + j];
#pragma unroll
                    for (int r = 0; r < rows; ++r)
                        sum[r][i][part] = fmaf(float(dot32(weights[r], v)), scales[r] * s, sum[r][i][part]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < rows; ++r) {
#pragma unroll
            for (int i = 0; i < tokens; ++i) {
                float v = folded_sum<lanes>(sum[r][i]);
                if (!lane && first + i < n)
                    op.out[(first + i) * op.w.rows + row + r * groups] = activate ? relu2(v) : v;
            }
        }
    }
}

// Token tiles lie on the fast grid axis. Workgroups that need the same
// weights are then dispatched together and share them in L2.
template <int tokens, int lanes, int cols, int threads, int rows, int steps, int N>
inline void launch_shared(Stream s, int n, Act a, Bundle<N> b, int outputs, bool activate) {
    constexpr int per_group = threads / lanes * rows * steps;
    dense_shared<tokens, lanes, cols, threads, rows, steps>
        <<<dim3((n + tokens - 1) / tokens, outputs / per_group), threads, 0, s>>>(b, a, n, activate);
}

// The bundled GDP and attention projections all take H inputs. Single
// matrices select their input width in linear() below.
template <int N, int cols = H, bool tuned = true>
inline void dense(Stream s, int n, const float *x, float *work, Bundle<N> b, bool activate = false,
                  bool local = false) {
    int rows = 0;
    for (auto op : b.ops)
        rows += op.w.rows;
#ifdef VEGART_NEMO_Q8_TRACE
    trace::ProjectionTrace sample(s, b.ops[0].w.cols, rows, N);
#endif
    int count = n * b.ops[0].w.cols;
    Act a;
    if (prepacked_x == x && prepacked.count == count) {
        a = prepacked.a;
        prepacked_x = nullptr;
    } else {
        a = tuned && count >= 131072 ? vector_pack(s, work, x, count) : pack(s, work, x, count, false);
    }
#ifdef VEGART_NEMO_Q8_TRACE
    sample.packed();
#endif
    // The LDS copy only pays off when many output rows reuse it. Smaller
    // matrices and other input widths were slower.
    if constexpr (cols == H)
        if (local && (rows >= 8192 ? n > 16 : rows >= 4096 && n >= 64))
            return launch_shared<4, 32, cols, 256, 2, 16>(s, n, a, b, rows, activate);
    auto launch = [&]<int tokens, int lanes, int threads = 256, int outputs = 2, int unroll = 1>() {
        constexpr int per_cta = (threads / lanes) * outputs;
        constexpr bool stripe = tuned && tokens >= 8 && cols != 768;
        int blocks = rows / per_cta;
        dim3 grid(blocks, (n + tokens - 1) / tokens);
        if constexpr (stripe) {
            constexpr int span = cols == 12288 ? 16 : cols == 1536 ? 64 : 32;
            if (n >= 16 && blocks % span == 0) {
                grid.x = span;
                grid.z = blocks / span;
            }
        }
        dense_tile<tokens, lanes, cols, threads, outputs, unroll, stripe>
            <<<grid, threads, 0, s>>>(b, a, n, activate);
    };
    if (n == 1) {
        if constexpr (cols == 768) {
            launch.template operator()<1, 16, 128, 1>();
        } else if constexpr (N == 1) {
            auto op = b.ops[0];
            // One wave per CTA schedules 3,072-column rows more evenly.
            if (decode_tiles && cols == H) {
                if (activate)
                    matvec<true, 64><<<rows, 64, 0, s>>>(op.out, op.w, a);
                else
                    matvec<false, 64><<<rows, 64, 0, s>>>(op.out, op.w, a);
            } else if (activate)
                matvec<true><<<rows / 4, 256, 0, s>>>(op.out, op.w, a);
            else
                matvec<false><<<rows / 4, 256, 0, s>>>(op.out, op.w, a);
        } else {
            launch.template operator()<1, 32, 256, 1>();
        }
        return;
    }
    // Specialize short verification tiles so a 3-token window never reads
    // or multiplies a fourth activation. Long tiles reuse each weight for
    // eight tokens and avoid unrolling the wide projections.
    auto verify = [&]<int tokens>() {
        if constexpr (tuned && (cols == 4096 || (cols == 12288 && tokens == 2)))
            launch.template operator()<tokens, 64, 256, 2, 2>();
        else if constexpr (tuned && cols == H && N == 1 && tokens == 2)
            launch.template operator()<tokens, 32, 128, 1, 2>();
        else if constexpr (tuned && cols == 768 && tokens == 4)
            launch.template operator()<tokens, 16, 128, 2, 2>();
        else if constexpr (cols == 4096)
            launch.template operator()<tokens, 32, 128, 2, 4>();
        else if constexpr (cols == 1536)
            launch.template operator()<tokens, 16, 256, 2, 4>();
        else if constexpr (cols == 768)
            launch.template operator()<tokens, 16, 128, 1>();
        else if constexpr (cols == H && (tokens == 2 || N == 3))
            launch.template operator()<tokens, 32, 128, 1>();
        else if constexpr (cols == H)
            launch.template operator()<tokens, 32>();
        else
            launch.template operator()<tokens, 64>();
    };
    if (n == 2)
        verify.template operator()<2>();
    else if (n == 3)
        verify.template operator()<3>();
    else if (n == 4)
        verify.template operator()<4>();
    else if constexpr (cols == H)
        launch.template operator()<8, 32, 128>();
    else if constexpr (cols == 768)
        launch.template operator()<8, 32>();
    else if constexpr (cols == 4096 || cols == 12288) {
        if (n >= 48)
            launch.template operator()<12, 64>();
        else
            launch.template operator()<8, 64>();
    } else
        launch.template operator()<8, 64>();
}

// Routers, recurrent gates, index projections and the vocabulary head use
// the unquantized FP32 input. Four adjacent columns per lane turn the head's
// byte loads into word loads. Finish XOR-2 and XOR-1 locally after XOR-4.
template <bool bf, int tokens, int width, int unroll, int rows, int threads>
__global__ void __launch_bounds__(threads, 1)
    project(float *__restrict__ out, Matrix w, const float *__restrict__ x, int n) {
    constexpr int lanes = 64 / width, groups = threads / lanes;
    int row = blockIdx.x * groups * rows + threadIdx.x / lanes;
    int lane = threadIdx.x % lanes, first = blockIdx.y * tokens;
    float sum[rows][tokens][width] = {};
#pragma unroll unroll
    for (int j = lane * width; j < H; j += 64) {
        float input[tokens][width];
#pragma unroll
        for (int t = 0; t < tokens; ++t) {
            const float *v = x + min(first + t, n - 1) * H + j;
#pragma unroll
            for (int b = 0; b < width; ++b)
                input[t][b] = v[b];
        }
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            int k = (row + r * groups) * H + j;
            float scale = 1.f;
            if constexpr (!bf)
                scale = __half2float(reinterpret_cast<const __half *>(w.data + w.rows * H)[k / 32]);
#pragma unroll
            for (int b = 0; b < width; ++b) {
                float weight = bf ? bf16(reinterpret_cast<const uint16_t *>(w.data)[k + b])
                                  : float(reinterpret_cast<const int8_t *>(w.data)[k + b]) * scale;
#pragma unroll
                for (int t = 0; t < tokens; ++t)
                    sum[r][t][b] = fmaf(weight, input[t][b], sum[r][t][b]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < rows; ++r) {
#pragma unroll
        for (int t = 0; t < tokens; ++t) {
            float *v = sum[r][t];
#pragma unroll
            for (int b = 0; b < width; ++b)
                v[b] = reduce<lanes>(v[b]);
            float dot = v[0];
            if constexpr (width == 4)
                dot = (v[0] + v[2]) + (v[1] + v[3]);
            if (!lane && first + t < n)
                out[(first + t) * w.rows + row + r * groups] = dot;
        }
    }
}
inline void precise(Stream s, int n, float *out, Matrix w, const float *x) {
    if (w.format == Bf16) {
        if (n == 1)
            project<true, 1, 1, 8, 1, 64><<<w.rows, 64, 0, s>>>(out, w, x, n);
        else if (n == 2)
            project<true, 2, 1, 4, 1, 64><<<w.rows, 64, 0, s>>>(out, w, x, n);
        else if (n == 3)
            project<true, 3, 1, 4, 1, 64><<<w.rows, 64, 0, s>>>(out, w, x, n);
        else if (n == 4)
            project<true, 4, 1, 4, 1, 64><<<w.rows, 64, 0, s>>>(out, w, x, n);
        else
            project<true, 8, 1, 4, 2, 64><<<dim3(w.rows / 2, (n + 7) / 8), 64, 0, s>>>(out, w, x, n);
    } else if (decode_tiles && w.rows == VOCAB && n >= 4) {
        // Four rows per lane group share each input load. Eight-token passes
        // halve the passes over the 855 MB head unless the last would hold
        // at most four tokens.
        if (n == 4 || (n > 8 && (n - 1) % 8 < 4))
            project<false, 4, 4, 1, 4, 128><<<dim3(w.rows / 32, (n + 3) / 4), 128, 0, s>>>(out, w, x, n);
        else
            project<false, 8, 4, 1, 4, 128><<<dim3(w.rows / 32, (n + 7) / 8), 128, 0, s>>>(out, w, x, n);
    } else if (n == 1) {
        project<false, 1, 4, 4, 1, 128><<<w.rows / 8, 128, 0, s>>>(out, w, x, n);
    } else if (n == 2) {
        // Short MTP verification windows need only the live vocabulary rows.
        project<false, 2, 4, 2, 2, 128><<<w.rows / 16, 128, 0, s>>>(out, w, x, n);
    } else if (n == 3) {
        project<false, 3, 4, 2, 2, 128><<<w.rows / 16, 128, 0, s>>>(out, w, x, n);
    } else {
        project<false, 4, 4, 1, 2, 128><<<dim3(w.rows / 16, (n + 3) / 4), 128, 0, s>>>(out, w, x, n);
    }
}
inline void linear(Stream s, int n, float *out, Matrix w, const float *x, float *temp,
                   bool activate = false, bool local = false) {
    if (w.format == Bf16 || w.rows == VOCAB)
        precise(s, n, out, w, x);
    else if (w.cols == H)
        dense<1, H>(s, n, x, temp, {{{out, w}}}, activate, local);
    else if (w.cols == 768)
        dense<1, 768>(s, n, x, temp, {{{out, w}}}, activate);
    else if (w.cols == 1536)
        dense<1, 1536>(s, n, x, temp, {{{out, w}}}, activate);
    else if (w.cols == 4096)
        dense<1, 4096>(s, n, x, temp, {{{out, w}}}, activate);
    else if (w.cols == 12288)
        dense<1, 12288>(s, n, x, temp, {{{out, w}}}, activate);
    else
        dense<1, 0>(s, n, x, temp, {{{out, w}}}, activate);
}

// A draft needs a greedy proposal, never a host vocabulary row. Compare
// ordered float bits then inverted token IDs. Non-finite logits outrank every
// finite key so errors in losing lanes cannot be hidden by the reduction.
using ProposalKey = unsigned long long;
__device__ inline ProposalKey best_key(ProposalKey k) {
#pragma unroll
    for (int d = 32; d; d >>= 1)
        k = max(k, __shfl_xor(k, d));
    return k;
}
constexpr int PROPOSAL_GROUPS = VOCAB / 256;
__global__ void proposal_groups(const float *logits, ProposalKey *groups) {
    unsigned t = blockIdx.y, lane = threadIdx.x;
    ProposalKey key = 0;
#pragma unroll
    for (unsigned j = 0; j < 256; j += 64) {
        unsigned token = blockIdx.x * 256 + j + lane;
        float x = logits[t * VOCAB + token];
        ProposalKey value = isfinite(x) ? (ProposalKey(ordered(x)) << 32) | ~token : ~0ull;
        key = max(key, value);
    }
    key = best_key(key);
    if (!lane)
        groups[t * PROPOSAL_GROUPS + blockIdx.x] = key;
}
__global__ void advance_draft(Row *meta, const ProposalKey *groups, unsigned *out) {
    int t = blockIdx.x, l = threadIdx.x;
    ProposalKey key = 0;
#pragma unroll
    for (int j = 0; j < PROPOSAL_GROUPS; j += 64)
        key = max(key, groups[t * PROPOSAL_GROUPS + j + l]);
    key = best_key(key);
    if (!l) {
        if (key == ~0ull) {
            out[t] = UINT32_MAX;
        } else {
            out[t] = meta[t].token = ~unsigned(key);
            ++meta[t].pos;
        }
    }
}
inline void propose(Stream s, Step p) {
    auto *groups = reinterpret_cast<ProposalKey *>(p.work);
    proposal_groups<<<dim3(PROPOSAL_GROUPS, p.rows), 64, 0, s>>>(p.logits, groups);
    advance_draft<<<p.rows, 64, 0, s>>>(p.meta, groups, p.draft_tokens);
}

// Eight lanes quantize one block. Exchange adjacent sets of four, so
// even and odd bytes match the low and high weight nibbles respectively.
__global__ void mx_pack4(Act a, const float4 *input) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float4 v = input[i];
    float d = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    d = fmaxf(d, vegart::vega_ds_swizzle_f32<0x101F>(d));
    d = fmaxf(d, vegart::vega_ds_swizzle_f32<0x081F>(d));
    d = fmaxf(d, vegart::vega_ds_swizzle_f32<0x041F>(d)) * (1.f / 127.f);
    if (!(i & 7))
        a.scale[i / 8] = d;
    auto byte = [&](float x) { return d == 0 ? 0u : unsigned(int(rintf(x / d))) & 255u; };
    unsigned self = byte(v.x) | (byte(v.y) << 8) | (byte(v.z) << 16) | (byte(v.w) << 24);
    unsigned other = vegart::vega_ds_swizzle_u32<0x041F>(self);
    reinterpret_cast<unsigned *>(a.q)[i] =
        __builtin_amdgcn_perm(other, self, (i & 1) ? 0x03010705u : 0x06040200u);
}

inline Act mx_pack(Stream s, float *work, const float *x, int count) {
    Act a{reinterpret_cast<Group32 *>(work), work + count / 4};
    mx_pack4<<<count / 256, 64, 0, s>>>(a, reinterpret_cast<const float4 *>(x));
    return a;
}

alignas(4) __device__ __constant__ int8_t mx_levels[16] = {0, 1,  2,  3,  4,  6,  8,  12,
                                                           0, -1, -2, -3, -4, -6, -8, -12};
__device__ __forceinline__ Group32 unpack(int4 q) {
    int2 a = iq4_table_lookup_gfx906(q.x, mx_levels), b = iq4_table_lookup_gfx906(q.y, mx_levels);
    int2 c = iq4_table_lookup_gfx906(q.z, mx_levels), d = iq4_table_lookup_gfx906(q.w, mx_levels);
    return {make_int4(a.x, a.y, b.x, b.y), make_int4(c.x, c.y, d.x, d.y)};
}
template<int width> struct Routes {
    int rank[width];
};
using Pair = Routes<4>;
template<int width> using TileRoutes = Routes<(width > 4 ? width : 4)>;
// One CTA groups the (token, rank) list by expert. Order within an expert
// is immaterial: both projections scatter back to the original rank, and the
// weighted sum still walks the ten ranks in order. At most `count` pairs.
template <int width = 2>
__global__ void group_routes(TileRoutes<width> *pairs, int *size, const int *ids, int count) {
    __shared__ int cursor, base[512];
    int l = threadIdx.x;
    if (!l)
        cursor = 0;
    base[l] = base[l + 256] = 0;
    __syncthreads();
    constexpr int items = BATCH * 10 / 256;
    int id[items], rank[items];
#pragma unroll
    for (int j = 0; j < items; ++j) {
        int i = l + j * 256;
        if (i < count) {
            id[j] = ids[i];
            rank[j] = atomicAdd(base + id[j], 1);
        }
    }
    __syncthreads();
    for (int i = l; i < 512; i += 256) {
        int n = base[i];
        if (n) {
            int first = atomicAdd(&cursor, (n + width - 1) / width);
            base[i] = first;
            // Mark only unused lanes in the final group. Every live
            // lane is assigned below, after the block-wide barrier.
            for (int j = n; j % width; ++j)
                pairs[first + n / width].rank[j % width] = -1;
        }
    }
    __syncthreads();
    if (!l)
        *size = cursor;
#pragma unroll
    for (int j = 0; j < items; ++j) {
        int i = l + j * 256;
        if (i < count)
            pairs[base[id[j]] + rank[j] / width].rank[rank[j] % width] = i;
    }
}
// W1 has 24 blocks: fold the otherwise idle lanes' XOR-16 and XOR-8
// additions locally, without contracting either addition with a multiply.
// W2 has 128 blocks and needs two successive FMAs per wave lane.
template <bool up, bool paired, int threads, int width = 2, int lanes = up ? 8 : 64,
          int rows = up ? 2 : 1, bool pad = false>
__global__ void __launch_bounds__(threads, 1)
    expert_tile(float *__restrict__ out, Matrix w, Act a, const int *__restrict__ ids, const TileRoutes<width> *pairs,
                const int *size, bool activate) {
    static_assert(up ? lanes == 8 : (lanes == 16 || lanes == 32 || lanes == 64));
    constexpr int blocks = up ? 24 : 128, parts = up ? 3 : 64 / lanes;
    constexpr int tokens = paired ? width : 1, groups = threads / lanes;
    int row = blockIdx.x * groups * rows + threadIdx.x / lanes, lane = threadIdx.x % lanes;
    int job = blockIdx.y;
    if (paired && job >= *size)
        return;
    TileRoutes<width> pair{{job, -1, -1, -1}};
    if constexpr (paired) {
#pragma unroll
        for (int i = 0; i < width; ++i)
            pair.rank[i] = pairs[job].rank[i];
    }
    int base = (ids[pair.rank[0]] * w.rows + row) * blocks;
    auto *q = reinterpret_cast<const int4 *>(w.data);
    auto *exponents = w.data + 512 * w.rows * (w.cols / 2);
#pragma unroll
    for (int r = 0; r < rows; ++r) {
        float sums[tokens][parts] = {};
#pragma unroll
        for (int j = 0; j < blocks / lanes; ++j) {
            int b = j * lanes + lane, k = base + r * groups * blocks + b;
            Group32 weight = unpack(q[k]);
            unsigned e = exponents[k];
            // E8M0 exponent 0 denotes 2^-127. Codebook units are halves.
            float d = e ? __uint_as_float(e << 23) * .5f : 0x1p-128f;
#pragma unroll
            for (int i = 0; i < tokens; ++i) {
                int rank = pair.rank[i];
                if constexpr (pad) {
                    // Benchmark only. Duplicate rank zero in unused compute
                    // lanes but suppress their stores below.
                    if (rank < 0)
                        rank = pair.rank[0];
                } else if (rank < 0) {
                    continue;
                }
                int index = (up ? rank / 10 : rank) * blocks + b;
                float z = float(dot32(weight, a.q[index])), scale = d * a.scale[index];
                if constexpr (up)
                    sums[i][j] = vegart::vega_fmul_rn(z, scale);
                else
                    sums[i][j % parts] = fmaf(z, scale, sums[i][j % parts]);
            }
        }
#pragma unroll
        for (int i = 0; i < tokens; ++i) {
            if (pair.rank[i] < 0)
                continue;
            float v;
            if constexpr (up) {
                float a = vegart::vega_fadd_rn(sums[i][0], sums[i][2]);
                v = reduce<lanes>(vegart::vega_fadd_rn(a, sums[i][1]));
            } else {
                v = folded_sum<lanes>(sums[i]);
            }
            if (!lane)
                out[pair.rank[i] * w.rows + row + r * groups] = activate ? relu2(v) : v;
        }
    }
}
// Routed experts with the same idea. One workgroup serves the ranks that
// share an expert. Weight unpacking, scale products and the reduction tree
// are those of expert_tile. Unused ranks are neither copied nor computed.
template <bool up, int threads, int lanes, int rows, int steps, int width = 8>
__global__ void __launch_bounds__(threads, 1)
    expert_shared(float *__restrict__ out, Matrix w, Act a, const int *__restrict__ ids,
                  const Routes<width> *pairs, const int *size, bool activate) {
    static_assert(up ? lanes == 8 : (lanes == 16 || lanes == 32 || lanes == 64));
    constexpr int blocks = up ? 24 : 128, parts = up ? 3 : 64 / lanes, groups = threads / lanes;
    int job = blockIdx.y;
    if (job >= *size)
        return;
    Routes<width> pair = pairs[job];
    __shared__ int4 x[2 * width * blocks];
    __shared__ float scale[width * blocks];
    for (int i = threadIdx.x; i < width * blocks; i += threads) {
        int rank = pairs[job].rank[i / blocks];
        if (rank < 0)
            continue;
        int k = (up ? rank / 10 : rank) * blocks + i % blocks;
        const auto *src = reinterpret_cast<const int4 *>(a.q + k);
        int slot = (i / blocks) * blocks + i;
        x[slot] = src[0];
        x[slot + blocks] = src[1];
        scale[i] = a.scale[k];
    }
    __syncthreads();
    int lane = threadIdx.x % lanes;
    auto *q = reinterpret_cast<const int4 *>(w.data);
    auto *exponents = w.data + 512 * w.rows * (w.cols / 2);
    for (int step = 0; step < steps; ++step) {
        int row = (blockIdx.x * steps + step) * groups * rows + threadIdx.x / lanes;
        int base = (ids[pair.rank[0]] * w.rows + row) * blocks;
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            float sums[width][parts] = {};
#pragma unroll
            for (int j = 0; j < blocks / lanes; ++j) {
                int b = j * lanes + lane, k = base + r * groups * blocks + b;
                Group32 weight = unpack(q[k]);
                unsigned e = exponents[k];
                float d = e ? __uint_as_float(e << 23) * .5f : 0x1p-128f;
#pragma unroll
                for (int i = 0; i < width; ++i) {
                    if (pair.rank[i] < 0)
                        continue;
                    int at = local_index(2 * i * blocks + b);
                    Group32 v{x[at], x[at + blocks]};
                    float z = float(dot32(weight, v)), unit = d * scale[i * blocks + b];
                    if constexpr (up)
                        sums[i][j] = vegart::vega_fmul_rn(z, unit);
                    else
                        sums[i][j % parts] = fmaf(z, unit, sums[i][j % parts]);
                }
            }
#pragma unroll
            for (int i = 0; i < width; ++i) {
                if (pair.rank[i] < 0)
                    continue;
                float v;
                if constexpr (up) {
                    float s = vegart::vega_fadd_rn(sums[i][0], sums[i][2]);
                    v = reduce<lanes>(vegart::vega_fadd_rn(s, sums[i][1]));
                } else {
                    v = folded_sum<lanes>(sums[i]);
                }
                if (!lane)
                    out[pair.rank[i] * w.rows + row + r * groups] = activate ? relu2(v) : v;
            }
        }
    }
}

// Groups of eight when every expert may leave one incomplete group.
inline int wide_jobs(int count) { return std::min(count, (count + 7 * 512) / 8); }

template<bool tuned = true>
inline void experts(Stream s, int count, float *out, Matrix w, const float *x, float *work, const int *ids,
                    const Pair *pairs, const int *size, bool activate, bool quad = false, bool wide = false,
                    bool local = false) {
    bool up = w.cols == 768;
#ifdef VEGART_NEMO_MX_TRACE
    int width = wide ? 8 : 4;
    trace::ProjectionTrace sample(s, w.cols, w.rows, pairs ? (quad ? width : 2) : 1);
#endif
    int elements = (up ? count / 10 : count) * w.cols;
    Act a = tuned && !up && count >= 30 ? mx_pack(s, work, x, elements)
                                        : pack(s, work, x, elements, true);
#ifdef VEGART_NEMO_MX_TRACE
    sample.packed();
#endif
    if (pairs && wide) {
        auto *eight = reinterpret_cast<const Routes<8> *>(pairs);
        int jobs = wide_jobs(count);
        if (local && up)
            expert_shared<true, 128, 8, 4, 4>
                <<<dim3(w.rows / 256, jobs), 128, 0, s>>>(out, w, a, ids, eight, size, activate);
        else if (local)
            expert_shared<false, 512, 32, 1, 8>
                <<<dim3(w.rows / 128, jobs), 512, 0, s>>>(out, w, a, ids, eight, size, activate);
        else if (up)
            expert_tile<true, true, 128, 8, 8, 4>
                <<<dim3(w.rows / 64, jobs), 128, 0, s>>>(out, w, a, ids, eight, size, activate);
        else
            expert_tile<false, true, 128, 8, 16>
                <<<dim3(w.rows / 8, jobs), 128, 0, s>>>(out, w, a, ids, eight, size, activate);
    } else if (pairs && quad) {
        // At most 512 incomplete groups. Four ranks share each MXFP4
        // weight load and unpack, preserving each rank's reduction order.
        int jobs = std::min(count, (count + 3 * 512) / 4);
        if (up)
            expert_tile<true, true, 128, 4>
                <<<dim3(w.rows / 32, jobs), 128, 0, s>>>(out, w, a, ids, pairs, size, activate);
        else {
            // Retain four original accumulators per thread. A larger
            // workgroup covers sixteen outputs with the same rank list.
            constexpr int threads = tuned ? 256 : 128;
            expert_tile<false, true, threads, 4, 16>
                <<<dim3(w.rows / (threads / 16), jobs), threads, 0, s>>>(out, w, a, ids, pairs, size, activate);
        }
    } else if (pairs) {
        int jobs = std::min(count, (count + 512) / 2);
        if (up) {
            // Pairs cover the same 32 outputs with one row per subwave.
            constexpr int threads = tuned ? 256 : 128;
            expert_tile<true, true, threads, 2, 8, tuned ? 1 : 2>
                <<<dim3(w.rows / 32, jobs), threads, 0, s>>>(out, w, a, ids, pairs, size, activate);
        } else
            expert_tile<false, true, 256, 2, 32>
                <<<dim3(w.rows / 8, jobs), 256, 0, s>>>(out, w, a, ids, pairs, size, activate);
    } else if (up) {
        expert_tile<true, false, 128, 2, 8, 1>
            <<<dim3(w.rows / 16, count), 128, 0, s>>>(out, w, a, ids, nullptr, nullptr, activate);
    } else {
        expert_tile<false, false, 128>
            <<<dim3(w.rows / 2, count), 128, 0, s>>>(out, w, a, ids, nullptr, nullptr, activate);
    }
}
} // namespace nemo
