#pragma once
#include "nemo_projection.cuh"

// Experimental dispatch for synthetic benchmarks. No serving defaults change.
namespace nemo::trials {

// Split a 96-block dot into (lane, lane+64) and (lane+32). Unlike
// a generic loop, no lane is masked on the second load, and only the
// left half needs an accumulator. Fold before reducing the 32 lanes.
template<int T, int R, int N>
__global__ void __launch_bounds__(128, 1) triple(Bundle<N> bundle, Act a, int n, bool activate) {
    constexpr int groups = 4;
    int row = blockIdx.x * groups * R + threadIdx.x / 32;
    int lane = threadIdx.x % 32, first = blockIdx.y * T;
    Projection op = bundle.ops[0];
#pragma unroll
    for (int i = 1; i < N; ++i) {
        if (row >= op.w.rows) {
            row -= op.w.rows;
            op = bundle.ops[i];
        }
    }
    const auto *q = reinterpret_cast<const Group32 *>(op.w.data);
    const auto *d = reinterpret_cast<const __half *>(op.w.data + op.w.rows * H);
    float acc[R][T] = {};
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        int j = lane + (p == 1 ? 64 : p == 2 ? 32 : 0);
        Group32 w[R];
        float scales[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            int k = (row + r * groups) * 96 + j;
            w[r] = q[k];
            scales[r] = __half2float(d[k]);
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            int k = min(first + t, n - 1) * 96 + j;
            auto x = a.q[k];
            float scale = a.scale[k];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float v = fmaf(float(dot32(w[r], x)), scales[r] * scale, p == 1 ? acc[r][t] : 0.f);
                acc[r][t] = p == 2 ? vegart::vega_fadd_rn(acc[r][t], v) : v;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = reduce<32>(acc[r][t]);
            if (!lane && first + t < n)
                op.out[(first + t) * op.w.rows + row + r * groups] = activate ? relu2(v) : v;
        }
    }
}

template<int K, int N>
inline void trial(int arm, Stream s, int n, const float *x, float *work, Bundle<N> b, bool activate) {
    if (!arm) {
        dense<N, K == 6144 ? 0 : K, false>(s, n, x, work, b, activate);
        return;
    }
    int rows = 0;
    for (auto op : b.ops)
        rows += op.w.rows;
    Act a = pack(s, work, x, n * K, false);
    auto tile = [&]<int T, int L, int B, int R, int U>() {
        constexpr int per = B / L * R;
        dim3 grid(rows / per, (n + T - 1) / T);
        dense_tile<T, L, K, B, R, U><<<grid, B, 0, s>>>(b, a, n, activate);
    };
    auto run = [&]<int T>() {
        constexpr int lanes = K == 768 || (K == 1536 && T <= 4) ? 16 : 32;
        constexpr int unroll = T == 8 || K == 6144 ? 1 : 2;
        constexpr int wide = K == 768 ? 32 : 64;
        if (arm == 1) tile.template operator()<T, lanes, 128, 1, unroll>();
        if (arm == 2) tile.template operator()<T, lanes, 128, 2, unroll>();
        if (arm == 3) tile.template operator()<T, wide, 128, 4, 1>();
        if (arm == 4) tile.template operator()<T, wide, 256, 2, unroll>();
        if constexpr (K == H) {
            constexpr int A = T > 4 ? 6 : T, B = T > 4 ? 4 : T;
            if (arm == 5) triple<A, 2><<<dim3(rows / 8, (n + A - 1) / A), 128, 0, s>>>(b, a, n, activate);
            if (arm == 6) triple<B, 4><<<dim3(rows / 16, (n + B - 1) / B), 128, 0, s>>>(b, a, n, activate);
        }
    };
    if (n == 1) run.template operator()<1>();
    else if (n == 2) run.template operator()<2>();
    else if (n == 3) run.template operator()<3>();
    else if (n == 4) run.template operator()<4>();
    else if (arm == 7) tile.template operator()<4, 32, 128, 4, 1>();
    else if (arm == 8) tile.template operator()<6, 32, 128, 2, 1>();
    else run.template operator()<8>();
}
} // namespace nemo::trials
