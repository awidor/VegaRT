/*
 * VegaRT Pure gfx906 Partial NEOX RoPE Table Builder & Apply Kernel.
 *
 * Host builds cos/sin tables in FP64 so every position matches the reference bit-for-bit;
 * device applies NEOX pairing `(i, i + n_rot/2)` on `[0..n_rot)` and preserves `[n_rot..head_dim)`.
 */
#include "vegart_kernels_internal.cuh"
#include "wave64.cuh"

#include <cmath>

namespace vegart::kernels {
namespace {

/* One thread per row eliminates any race when `x == out` (in-place rotation). */
__global__ void __launch_bounds__(128)
rope_neox_kernel(const float* __restrict__ x, float* __restrict__ out, int64_t rows,
                 int head_dim, int n_rot, const float* __restrict__ cos_tab,
                 const float* __restrict__ sin_tab, const uint32_t* __restrict__ pos) {
    const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const int half = n_rot >> 1;
    const float* xr = x + r * head_dim;
    float* orow = out + r * head_dim;

    if (out != x) {
        for (int d = n_rot; d < head_dim; ++d) orow[d] = xr[d];
    }
    const size_t toff = static_cast<size_t>(pos[r]) * static_cast<size_t>(half);
    for (int i = 0; i < half; ++i) {
        const float a = xr[i];
        const float b = xr[half + i];
        const float c = cos_tab[toff + i];
        const float s = sin_tab[toff + i];
        orow[i] = a * c - b * s;
        orow[half + i] = a * s + b * c;
    }
}

} /* namespace */

void build_rope_table_host(int n_rot, double theta, int max_pos, float* cos_tab, float* sin_tab) noexcept {
    if (!cos_tab || !sin_tab || n_rot <= 0 || (n_rot & 1) != 0 || max_pos <= 0) return;
    const int half = n_rot / 2;
    for (int p = 0; p < max_pos; ++p) {
        for (int i = 0; i < half; ++i) {
            const double inv = std::pow(theta, -2.0 * static_cast<double>(i) / static_cast<double>(n_rot));
            const double ang = static_cast<double>(p) * inv;
            cos_tab[static_cast<size_t>(p) * half + i] = static_cast<float>(std::cos(ang));
            sin_tab[static_cast<size_t>(p) * half + i] = static_cast<float>(std::sin(ang));
        }
    }
}

VegaStatus launch_rope_neox_apply(const float* x, float* out, int64_t rows, int head_dim, int n_rot,
                                  const float* cos_tab, const float* sin_tab, const uint32_t* pos,
                                  hipStream_t stream) noexcept {
    if (rows <= 0 || n_rot <= 0) return VEGA_OK;
    if (!x || !out || !cos_tab || !sin_tab || !pos || (n_rot & 1) != 0 || n_rot > head_dim) {
        return VEGA_ERR_INVALID_ARG;
    }
    const unsigned grid = static_cast<unsigned>((rows + 127) / 128);
    rope_neox_kernel<<<grid, 128, 0, stream>>>(x, out, rows, head_dim, n_rot, cos_tab, sin_tab, pos);
    return status_from_hip(hipGetLastError());
}

} /* namespace vegart::kernels */
