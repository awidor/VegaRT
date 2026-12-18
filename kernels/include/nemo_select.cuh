#pragma once
#include "nemo.cuh"

namespace nemo {
struct Cut {
    unsigned key, need;
};
// Inclusive scan within one wave. Both histograms and position counts
// are integral; there is no floating-point reduction in the selector.
__device__ __forceinline__ unsigned scan(unsigned x, int lane) {
#pragma unroll
    for (int d = 1; d < 64; d *= 2) {
        unsigned y = __shfl_up(x, d);
        if (lane >= d)
            x += y;
    }
    return x;
}
// Each lane owns four descending bins. Exactly one interval contains the
// requested rank. Keep its residual rank for the next byte (and final ties).
__device__ inline void choose(const unsigned *hist, int shift, Cut prev, Cut *next) {
    int l = threadIdx.x;
    if (l >= 64)
        return;
    int bin = 255 - 4 * l;
    unsigned a = hist[bin], b = hist[bin - 1], c = hist[bin - 2], d = hist[bin - 3];
    unsigned total = a + b + c + d, before = scan(total, l) - total;
    if (before < prev.need && prev.need <= before + total) {
        unsigned rank = prev.need - before;
        if (rank > a + b + c)
            *next = {prev.key | (unsigned(bin - 3) << shift), rank - a - b - c};
        else if (rank > a + b)
            *next = {prev.key | (unsigned(bin - 2) << shift), rank - a - b};
        else if (rank > a)
            *next = {prev.key | (unsigned(bin - 1) << shift), rank - a};
        else
            *next = {prev.key | (unsigned(bin) << shift), rank};
    }
}
__device__ inline void histogram(unsigned *hist, const float *x, int start, int end, unsigned wanted,
                                 int shift) {
    unsigned mask = ~(0xffffffffu >> (24 - shift));
#pragma unroll 4
    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        unsigned key = ordered(x[i]);
        if ((key & mask) == wanted)
            atomicAdd(&hist[(key >> shift) & 255], 1u);
    }
}
// A wave owns a contiguous range in both passes. Count strict winners and
// ties independently, then write in causal position order. Earlier waves
// consume the tie budget first, independent of block scheduling.
template <bool write>
__device__ inline uint2 compact_range(const float *x, int start, int end, unsigned key, uint2 counts,
                                      unsigned *out) {
    int lane = threadIdx.x & 63;
    unsigned long long lower = (1ull << lane) - 1;
    for (int i = start + lane; i < end; i += 64) {
        unsigned u = ordered(x[i]);
        auto eq = __ballot(u == key);
        if constexpr (write) {
            bool take = u > key || (u == key && __popcll(eq & lower) < counts.y);
            auto mask = __ballot(take);
            if (take)
                out[counts.x + __popcll(mask & lower)] = i;
            counts.x += __popcll(mask);
            counts.y -= min(counts.y, unsigned(__popcll(eq)));
        } else {
            counts.x += __popcll(__ballot(u > key));
            counts.y += __popcll(eq);
        }
    }
    return counts;
}
__device__ inline uint2 position(unsigned greater, unsigned equal, unsigned budget) {
    unsigned used = min(equal, budget);
    return make_uint2(greater + used, budget - used);
}
// Ordinary contexts fit one workgroup per query. Do all four MSD passes
// here to avoid a device-wide synchronization after each histogram.
__global__ void select_row(const Row *meta, int begin, const float *scores, int pitch, unsigned *out) {
    int row = blockIdx.x, t = threadIdx.x, wave = t / 64;
    int end = meta[row].pos + 1;
    if (end - begin <= TOP)
        return;
    const float *x = scores + row * pitch;
    __shared__ unsigned hist[256];
    __shared__ Cut winner;
    __shared__ uint2 counts[16];
    Cut cutoff{0, TOP};
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (t < 256)
            hist[t] = 0;
        __syncthreads();
        histogram(hist, x, begin, end, cutoff.key, shift);
        __syncthreads();
        choose(hist, shift, cutoff, &winner);
        __syncthreads();
        cutoff = winner;
    }
    int span = ((end - begin + 1023) / 1024) * 64;
    int start = begin + span * wave, stop = min(start + span, end);
    uint2 c = compact_range<false>(x, start, stop, cutoff.key, {}, nullptr);
    if (!(t & 63))
        counts[wave] = c;
    __syncthreads();
    unsigned greater = 0, equal = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        if (j < wave) {
            greater += counts[j].x;
            equal += counts[j].y;
        }
    }
    compact_range<true>(x, start, stop, cutoff.key, position(greater, equal, cutoff.need), out + row * TOP);
}

// Above 32k positions, shard a row across CUs. Partial histograms are
// reused for range counts after the last byte, so space is O(window/16).
constexpr int RADIX_CHUNK = 4096, COMPACT_CHUNK = 1024;
__global__ void partial_hist(const Row *meta, int begin, const float *scores, int pitch, int shift,
                             const Cut *cuts, unsigned *bins) {
    __shared__ unsigned hist[256];
    int l = threadIdx.x, g = blockIdx.x, t = blockIdx.y, start = begin + g * RADIX_CHUNK;
    if (int(meta[t].pos) + 1 - begin <= TOP)
        return;
    unsigned key = shift == 24 ? 0 : cuts[t].key;
    hist[l] = 0;
    __syncthreads();
    histogram(hist, scores + t * pitch, start, min(int(meta[t].pos) + 1, start + RADIX_CHUNK), key, shift);
    __syncthreads();
    bins[(t * gridDim.x + g) * 256 + l] = hist[l];
}
__global__ void tally(const Row *meta, int begin, Cut *cuts, int groups, int shift, const unsigned *bins) {
    int row = blockIdx.x, l = threadIdx.x;
    if (int(meta[row].pos) + 1 - begin <= TOP) {
        if (!l)
            cuts[row] = {};
        return;
    }
    Cut old = shift == 24 ? Cut{0, TOP} : cuts[row];
    __shared__ unsigned hist[256];
    unsigned v = 0;
#pragma unroll 8
    for (int i = 0; i < groups; ++i)
        v += bins[(row * groups + i) * 256 + l];
    hist[l] = v;
    __syncthreads();
    choose(hist, shift, old, cuts + row);
}
template <bool write>
__global__ void compact_rows(const Row *meta, int begin, const float *scores, int pitch, const Cut *cuts,
                             uint2 *counts, unsigned *out, int groups) {
    int row = blockIdx.y, g = blockIdx.x * 4 + threadIdx.x / 64;
    if (g >= groups)
        return;
    int end = meta[row].pos + 1;
    int start = begin + g * COMPACT_CHUNK, index = row * groups + g;
    if (end - begin <= TOP) {
        if (!write && !(threadIdx.x & 63))
            counts[index] = {};
        return;
    }
    auto c = compact_range<write>(scores + row * pitch, start, min(start + COMPACT_CHUNK, end), cuts[row].key,
                                  write ? counts[index] : uint2{}, out + row * TOP);
    if (!write && !(threadIdx.x & 63))
        counts[index] = c;
}
__global__ void range_starts(uint2 *counts, int groups, const Cut *cuts) {
    int t = blockIdx.x, l = threadIdx.x;
    counts += t * groups;
    unsigned greater = 0, equal = 0, budget = cuts[t].need;
    for (int j = 0; j < groups; j += 64) {
        int i = j + l;
        uint2 c = i < groups ? counts[i] : uint2{};
        unsigned a = greater + scan(c.x, l), b = equal + scan(c.y, l);
        if (i < groups)
            counts[i] = position(a - c.x, b - c.y, budget);
        greater = __shfl(a, 63);
        equal = __shfl(b, 63);
    }
}
inline void select_keys(Stream s, const Row *meta, int n, int begin, const float *scores, int pitch,
                        unsigned *out, float *scratch) {
    if (pitch <= 32768) {
        select_row<<<n, 1024, 0, s>>>(meta, begin, scores, pitch, out);
        return;
    }
    auto *cuts = reinterpret_cast<Cut *>(scratch);
    auto *bins = reinterpret_cast<unsigned *>(cuts + n);
    int groups = (pitch + RADIX_CHUNK - 1) / RADIX_CHUNK;
    for (int shift = 24; shift >= 0; shift -= 8) {
        partial_hist<<<dim3(groups, n), 256, 0, s>>>(meta, begin, scores, pitch, shift, cuts, bins);
        tally<<<n, 256, 0, s>>>(meta, begin, cuts, groups, shift, bins);
    }
    int ranges = (pitch + COMPACT_CHUNK - 1) / COMPACT_CHUNK;
    auto *counts = reinterpret_cast<uint2 *>(bins);
    dim3 grid((ranges + 3) / 4, n);
    compact_rows<false><<<grid, 256, 0, s>>>(meta, begin, scores, pitch, cuts, counts, out, ranges);
    range_starts<<<n, 64, 0, s>>>(counts, ranges, cuts);
    compact_rows<true><<<grid, 256, 0, s>>>(meta, begin, scores, pitch, cuts, counts, out, ranges);
}
} // namespace nemo
