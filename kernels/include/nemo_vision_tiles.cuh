#pragma once
#include "nemo.cuh"

namespace nemo {
// The FFN's existing workspace is unused until attention finishes.
// Store K then V in head-major order. A whole key is one Wave64 load.
__global__ void head_major(float2 *dst, const float2 *k, const float2 *v, int n) {
    int t = blockIdx.x / 16, head = blockIdx.x % 16;
    int j = blockIdx.x * 64 + threadIdx.x;
    int i = (head * n + t) * 64 + threadIdx.x;
    dst[i] = k[j];
    dst[n * 1024 + i] = v[j];
}

template<int P> __device__ __forceinline__ float reduce_visual(float (&dots)[P]) {
    static_assert(P == 8);
#pragma unroll
    for (int step = P/2; step; step/=2) {
#pragma unroll
        for (int i=0; i<step; ++i)
            dots[i] = vegart::vega_fadd_rn(dots[i], dots[i+step]);
    }
    float a = dots[0] + vegart::vega_ds_swizzle_f32<0x101F>(dots[0]);
    a += vegart::vega_ds_swizzle_f32<0x081F>(a);
    return a + vegart::vega_ds_swizzle_f32<0x041F>(a);
}

// Match the wave64 XOR tree by folding outer pairs in each lane.
// Subwaves of the same wave process adjacent queries of the same head.
template<int Keys, int Q>
__global__ void __launch_bounds__(64, 1)
    attention_fold(float2 *out, const float2 *q, const float2 *k, const float2 *v, int n) {
    constexpr int L = 8, P = 64 / L;
    static_assert(Keys == 1 || Keys == 2);
    int first = blockIdx.x * (Q * P) + (threadIdx.x / L) * Q;
    int lane = blockIdx.y * 64 + threadIdx.x % L;
    float2 query[Q][P];
    float hi[Q], den[Q] = {}, x[Q][P] = {}, y[Q][P] = {};
#pragma unroll
    for (int r = 0; r < Q; ++r) {
        hi[r] = -INFINITY;
#pragma unroll
        for (int p = 0; p < P; ++p)
            query[r][p] = q[min(first+r,n-1)*1024 + lane + p*L];
    }
    for (int i = 0; i < n; i += Keys) {
        float2 values[Keys][P];
        float scores[Keys][Q];
#pragma unroll
        for (int j = 0; j < Keys; ++j) {
            float dots[Q][P];
#pragma unroll
            for (int p = 0; p < P; ++p) {
                int pos = (int(blockIdx.y)*n + i+j)*64 + threadIdx.x % L + p*L;
                float2 key = k[pos];
                values[j][p] = v[pos];
#pragma unroll
                for (int r = 0; r < Q; ++r)
                    dots[r][p] = fmaf(query[r][p].x, key.x, query[r][p].y * key.y);
            }
#pragma unroll
            for (int r = 0; r < Q; ++r)
                scores[j][r] = reduce_visual(dots[r]) * 0.08838834764831845f;
        }
#pragma unroll
        for (int j = 0; j < Keys; ++j) {
#pragma unroll
            for (int r = 0; r < Q; ++r) {
                float d = scores[j][r], next = fmaxf(hi[r], d);
                float f = expf(hi[r]-next), g = expf(d-next);
#pragma unroll
                for (int p = 0; p < P; ++p) {
                    x[r][p] = fmaf(x[r][p], f, values[j][p].x * g);
                    y[r][p] = fmaf(y[r][p], f, values[j][p].y * g);
                }
                den[r] = fmaf(den[r], f, g);
                hi[r] = next;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Q; ++r)
        if (first+r < n) {
#pragma unroll
            for (int p = 0; p < P; ++p)
                out[(first+r)*1024+lane+p*L] = make_float2(x[r][p]/den[r], y[r][p]/den[r]);
        }
}
// Tile sizes are multiples of 16. The image tower's input widths are
// multiples of four, including the 588-element patch convolution.
template<int R, int C, bool vector>
__global__ void __launch_bounds__(256, 1)
    vision_mm(float *dst, const float *x, const uint16_t *w, int m, int n, int k, bool residual) {
    static_assert(R % 4 == 0 && C % 4 == 0);
    constexpr int M = R * 16, N = C * 16;
    __shared__ float a[16][M + 1], b[16][N + 1];
    const int u = threadIdx.x, v = threadIdx.y;
    const int r0 = blockIdx.y * M, c0 = blockIdx.x * N;
    float sum[R][C] = {};
    for (int j = 0; j < k; j += 16) {
        if constexpr (vector) {
            int tid = 16 * v + u, off = (tid % 4) * 4;
#pragma unroll
            for (int t = 0; t < M; t += 64) {
                int row = t + tid / 4;
                float4 vec = {};
                if (r0 + row < m && j + off < k)
                    vec = *reinterpret_cast<const float4 *>(x + (r0 + row) * k + j + off);
                a[off][row] = vec.x;
                a[off+1][row] = vec.y;
                a[off+2][row] = vec.z;
                a[off+3][row] = vec.w;
            }
#pragma unroll
            for (int t = 0; t < N; t += 64) {
                int col = t + tid / 4;
                ushort4 vec = {};
                if (j + off < k)
                    vec = *reinterpret_cast<const ushort4 *>(w + (c0 + col) * k + j + off);
                b[off][col] = bf16(vec.x);
                b[off+1][col] = bf16(vec.y);
                b[off+2][col] = bf16(vec.z);
                b[off+3][col] = bf16(vec.w);
            }
        } else {
#pragma unroll
            for (int t = 0; t < R; ++t) {
                int i = v + 16 * t;
                a[u][i] = r0+i < m && j+u < k ? x[(r0+i)*k+j+u] : 0.f;
            }
#pragma unroll
            for (int t = 0; t < C; ++t) {
                int i = v + 16 * t;
                b[u][i] = j+u < k ? bf16(w[(c0+i)*k+j+u]) : 0.f;
            }
        }
        __syncthreads();
#pragma unroll 4
        for (int z = 0; z < 16; ++z) {
#pragma unroll
            for (int i = 0; i < R; ++i) {
#pragma unroll
                for (int l = 0; l < C; ++l)
                    sum[i][l] += a[z][v+i*16] * b[z][u+l*16];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < R; ++i) {
        int row = r0 + v + i * 16;
        if (row >= m) break;
#pragma unroll
        for (int l = 0; l < C; ++l) {
            int index = row * n + c0 + u + 16 * l;
            dst[index] = residual ? dst[index] + sum[i][l] : sum[i][l];
        }
    }
}
} // namespace nemo
