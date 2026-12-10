/*
 * VegaRT Pure gfx906 Wave64 Query-Sparse Attention (QSA) & Unified Paged k8v4 + idx_pooled Kernels.
 *
 * Single compile-time KV layout (`K8V4BlockLayoutDev`, zero runtime KV mode switches):
 *   - `launch_fwht256`: Orthonormal 256-point Fast Walsh-Hadamard Transform (`scale = 1/16`)
 *     protecting `Q4_0` V quantization against outlier channels (self-inverse).
 *   - `launch_kv_append_k8v4_paged`: Appends INT8-grouped K (group=64, 528 B/tok) + Q4_0 FWHT V
 *     (group=32, 288 B/tok) directly into unified 64-token CoW physical blocks via `page_table`.
 *   - `launch_qsa_indexer_append_paged`: FP16-rounded 4-token sequential mean + RMSNorm + NeoX RoPE
 *     at `4*b`, writing FP32 `idx_pooled[128]` directly into the same CoW physical block (`page_table[b]`).
 *   - `launch_qsa_score_fdot2_paged`: `v_dot2_f32_f16` sparse page scorer reading
 *     paged `idx_pooled` through `page_table` with mandatory **strict causal `idx_pooled`** masking.
 *   - `launch_qsa_topk_split`: Deterministic radix/threshold top-k emitting exact
 *     selected cell IDs (`page * 4 + 0..3`, capped at `<= qpos`) and widths (`0` diffs).
 *   - `launch_qsa_decode_attn_paged`: Wave64 split-chunk + merge decode attention.
 *   - `launch_qsa_prompt_attn_grouped_paged`: Wave64 grouped prompt attention.
 *   - `launch_qsa_gate_attn`: Separate full IEEE `expf` sigmoid output gate (`FUSE_EPILOGUE=0`).
 *
 * Zero fast-math, zero scratch spills, wave64 native.
 */
#include "vegart_kernels_internal.cuh"
#include "wave64.cuh"

#include <cfloat>

namespace vegart::kernels {

namespace {

constexpr int kHd = kQsaHeadDim;       /* 256 */
constexpr int kGqa = kQsaGqa;          /* 12 */
constexpr int kKvHeads = kQsaNHeadKv;  /* 2 */
constexpr int kIdxD = kIdxDim;         /* 128 */
constexpr int kIdxH = kIdxQHeads;      /* 4 */
constexpr int kAttnChunk = 64;

/* Orthonormal 256-point FWHT (`1/16` scale). 1 CTA = 128 threads handles 1 row of 256 floats. */
__global__ void __launch_bounds__(128)
fwht256_kernel(const float* __restrict__ src, float* __restrict__ dst, int64_t n_rows) {
    __shared__ float s[256];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= n_rows) return;

    const int t = static_cast<int>(threadIdx.x);
    const float* r_in = src + row * 256;
    float* r_out = dst + row * 256;
    s[t] = r_in[t];
    s[t + 128] = r_in[t + 128];
    __syncthreads();

#pragma unroll
    for (int step = 1; step < 256; step <<= 1) {
        const int block = t / step;
        const int idx_in = t % step;
        const int i0 = block * (2 * step) + idx_in;
        const int i1 = i0 + step;
        const float a = s[i0];
        const float b = s[i1];
        __syncthreads();
        s[i0] = vega_fadd_rn(a, b);
        s[i1] = vega_fsub_rn(a, b);
        __syncthreads();
    }

    constexpr float kNorm = 0.0625f; /* 1 / sqrt(256) */
    r_out[t] = vega_fmul_rn(s[t], kNorm);
    r_out[t + 128] = vega_fmul_rn(s[t + 128], kNorm);
}

/*
 * Append K (INT8 group=64 -> 66 B/group * 8 groups = 528 B/tok) and
 * FWHT-rotated V (Q4_0 group=32 -> 18 B/group * 16 groups = 288 B/tok)
 * into `kv_pool_base` via `page_table[pos / 4]`.
 *
 * Grid = n_tokens, Block = 512 (8 wave64s: each wave64 handles 1 K group of 64 elems,
 * and each subwave32 handles 1 V group of 32 elems!).
 */
__global__ void __launch_bounds__(512)
kv_append_k8v4_paged_kernel(uint8_t* __restrict__ kv_pool_base,
                            K8V4BlockLayoutDev layout,
                            uint32_t qsa_layer_idx,
                            const uint32_t* __restrict__ page_table,
                            const uint32_t* __restrict__ token_positions,
                            const float* __restrict__ k_f32,
                            const float* __restrict__ v_fwht_f32,
                            int n_tokens) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= n_tokens) return;
    const int tid = static_cast<int>(threadIdx.x); /* 0..511 */
    const uint32_t pos = token_positions[tok];
    const uint32_t hw_page = page_table[pos >> 2];
    const uint32_t slot_in_page = pos & 3u;

    /* 1. K: 8 groups of 64 elements (1 wave64 per group), quantized against stored FP16 scale. */
    {
        const int grp = tid >> 6;  /* 0..7 */
        const int lane = tid & 63; /* 0..63 */
        const float kv = k_f32[static_cast<size_t>(tok) * kKvElemsPerTok + tid];
        const float amax = wave64_max(fabsf(kv));
        const uint16_t d16 = f16_from_f32(amax / 127.0f);
        const float sf = f32_from_f16(d16);
        int q = 0;
        if (sf > 0.0f) {
            q = __float2int_rn(kv / sf);
            q = max(-127, min(127, q));
        }
        uint8_t* dst = kv_pool_base + layout.k_row_offset_page(hw_page, qsa_layer_idx, slot_in_page)
                     + static_cast<size_t>(grp) * kK8GroupBytes;
        if (lane == 0) {
            dst[0] = static_cast<uint8_t>(d16 & 0xFFu);
            dst[1] = static_cast<uint8_t>(d16 >> 8);
        }
        dst[2 + lane] = static_cast<uint8_t>(static_cast<int8_t>(q));
    }

    /* 2. V (FWHT-rotated): 16 Q4_0 blocks of 32 elements (signed-max GGML q4_0, all 16 levels -8..+7). */
    {
        const int blk = tid >> 5;   /* 0..15 */
        const int lane = tid & 31;  /* 0..31 */
        const float vv = v_fwht_f32[static_cast<size_t>(tok) * kKvElemsPerTok + tid];
        float amax = fabsf(vv);
        float mval = vv;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float oa = __shfl_xor(amax, off, 32);
            const float ov = __shfl_xor(mval, off, 32);
            if (oa > amax || (oa == amax && ov > mval)) {
                amax = oa;
                mval = ov;
            }
        }
        const float d = mval / -8.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        const int qi = (d != 0.0f) ? max(0, min(15, __float2int_rz(vv * id + 8.5f))) : 8;
        /* Pair low nibble (lane 0..15) with high nibble (lane 16..31) via shuffle xor 16. */
        const int partner_q = __shfl_xor(qi, 16, 32);
        uint8_t* dst = kv_pool_base + layout.v_row_offset_page(hw_page, qsa_layer_idx, slot_in_page)
                     + static_cast<size_t>(blk) * kV4GroupBytes;
        if (lane == 0) {
            const uint16_t d16 = f16_from_f32(d);
            dst[0] = static_cast<uint8_t>(d16 & 0xFFu);
            dst[1] = static_cast<uint8_t>(d16 >> 8);
        }
        if (lane < 16) {
            dst[2 + lane] = static_cast<uint8_t>((qi & 0x0F) | ((partner_q & 0x0F) << 4));
        }
    }
}

/*
 * Paged QSA indexer append (matches `native_qsa_indexer.cu` bit-for-bit):
 *   - Runs sequentially across `n_tokens` in one CTA of 128 threads (2 wave64s) so `tail` & `dead`
 *     are strictly chronological and written directly into `layout.idx_page_offset_page(hw_page, layer)`.
 */
__global__ void __launch_bounds__(128)
qsa_indexer_append_paged_kernel(uint8_t* __restrict__ kv_pool_base,
                                K8V4BlockLayoutDev layout,
                                uint32_t qsa_layer_idx,
                                const uint32_t* __restrict__ page_table,
                                const uint32_t* __restrict__ token_positions,
                                const float* __restrict__ raw_idx_k,
                                const float* __restrict__ gamma,
                                float eps,
                                float* __restrict__ slot_tail,
                                float* __restrict__ slot_dead,
                                const float* __restrict__ rope_cos,
                                const float* __restrict__ rope_sin,
                                int n_tokens) {
    __shared__ float s_vals[kIdxD];
    __shared__ float s_wave[2];

    const int d = static_cast<int>(threadIdx.x); /* 0..127 */
    constexpr int kRotHalf = kQsaNRot / 2;       /* 32 */

    for (int step = 0; step < n_tokens; ++step) {
        const uint32_t pos = token_positions[step];
        const uint32_t slot = pos & 3u;
        /* Match llama.cpp SET_ROWS/GET_ROWS FP16 rounding before pooling. */
        const float incoming = f32_from_f16(f16_from_f32(raw_idx_k[static_cast<size_t>(step) * kIdxD + d]));
        if (slot < 3u) {
            slot_tail[static_cast<size_t>(slot) * kIdxD + d] = incoming;
        }

        if (pos == 0u || slot == 3u) {
            float sum = (pos == 0u) ? incoming : slot_tail[d];
#pragma unroll
            for (int j = 1; j < 4; ++j) {
                const float term = (pos == 0u || j == 3) ? incoming : slot_tail[static_cast<size_t>(j) * kIdxD + d];
                sum = vega_fadd_rn(sum, term);
            }
            const float mean = vega_fmul_rn(0.25f, sum);
            const float sq = wave64_sum(vega_fmul_rn(mean, mean));
            if ((d & 63) == 0) s_wave[d >> 6] = sq;
            __syncthreads();
            const float ss = vega_fadd_rn(s_wave[0], s_wave[1]);
            const float scale = rsqrtf(ss / static_cast<float>(kIdxD) + eps);
            s_vals[d] = scale * mean * gamma[d];
            __syncthreads();

            float y = s_vals[d];
            if (d < kQsaNRot) {
                const uint32_t b = pos >> 2;
                const uint32_t rope_pos = (pos == 0u) ? 0u : (4u * b);
                const int pair = d % kRotHalf;
                const float c = rope_cos[static_cast<size_t>(rope_pos) * kRotHalf + pair];
                const float s = rope_sin[static_cast<size_t>(rope_pos) * kRotHalf + pair];
                const float a = s_vals[pair];
                const float z = s_vals[pair + kRotHalf];
                y = (d < kRotHalf) ? (a * c - z * s) : (a * s + z * c);
            }

            const uint32_t b = pos >> 2;
            const uint32_t hw_page = page_table[b];
            float* dst = reinterpret_cast<float*>(
                kv_pool_base + layout.idx_page_offset_page(hw_page, qsa_layer_idx));
            dst[d] = y;
            if (pos == 0u) {
                slot_dead[d] = y;
            }
        }
        __syncthreads();
    }
}

/*
 * `v_dot2_f32_f16` Paged Sparse Page Scorer with Mandatory Strict Causal Masking.
 *
 * Computes `score[q, p] = sum_{h=0..3} ReLU(dot(q_idx[q, h, :], idx_pooled[page_table[p], :]))`
 * (or exact FP32/FP16x2 dot matching Qwen3.8-Flash-Next QSA indexer: mean/sum over 4 index query heads
 * of `max(0, dot)`).
 *
 * Strict Causal Contract (AGENTS.md):
 *   - Future pages `p > qpos / 4` receive `-FLT_MAX`.
 *   - Current partial page `p == qpos / 4` receives `+FLT_MAX` (always selected, never reads
 *     unmasked future tokens in that 4-token page during multi-token prefill/verify!).
 *   - Completed pages `p < qpos / 4` are scored using `v_dot2_f32_f16` against paged `idx_pooled`.
 */
__global__ void __launch_bounds__(256)
qsa_score_fdot2_paged_kernel(const uint8_t* __restrict__ kv_pool_base,
                             K8V4BlockLayoutDev layout,
                             uint32_t qsa_layer_idx,
                             const uint32_t* __restrict__ page_table,
                             const float* __restrict__ q_idx,
                             const uint32_t* __restrict__ query_positions,
                             int n_queries,
                             int max_pages,
                             int strict_causal,
                             float* __restrict__ out_scores) {
    /* 1 CTA (4 wave64s = 256 threads) scores 4 pages for 1 query (each wave handles 1 page `p`). */
    const int qi = static_cast<int>(blockIdx.y);
    if (qi >= n_queries) return;

    const int wave = static_cast<int>(threadIdx.x >> 6);
    const int lane = static_cast<int>(threadIdx.x & 63);
    const int p = static_cast<int>(blockIdx.x) * 4 + wave;
    if (p >= max_pages) return;

    const uint32_t qpos = query_positions[qi];
    const uint32_t cur_page = qpos >> 2;

    if (static_cast<uint32_t>(p) > cur_page) {
        if (lane == 0) out_scores[static_cast<size_t>(qi) * max_pages + p] = -FLT_MAX;
        return;
    }
    if (strict_causal != 0 && static_cast<uint32_t>(p) == cur_page && (qpos & 3u) != 3u) {
        if (lane == 0) out_scores[static_cast<size_t>(qi) * max_pages + p] = FLT_MAX;
        return;
    }

    const uint32_t hw_page = page_table[p];
    const float* pk = reinterpret_cast<const float*>(
        kv_pool_base + layout.idx_page_offset_page(hw_page, qsa_layer_idx));

    /* Exact FP32 dot across 128 dims (each wave64 lane handles 2 dims)
     * without FP16 rounding perturbation near the top-512 selection boundary. */
    const int d0 = 2 * lane;
    const float k0 = pk[d0];
    const float k1 = pk[d0 + 1];

    const float* q_base = q_idx + static_cast<size_t>(qi) * (kIdxH * kIdxD);
    const float inv_sqrt_d = rsqrtf(static_cast<float>(kIdxD));
    float total_score = 0.0f;
#pragma unroll
    for (int h = 0; h < kIdxH; ++h) {
        const float* qh = q_base + h * kIdxD;
        const float partial = vega_fadd_rn(vega_fmul_rn(qh[d0], k0), vega_fmul_rn(qh[d0 + 1], k1));
        const float dot = wave64_sum(partial);
        if (lane == 0) {
            total_score = vega_fadd_rn(total_score, vega_fmul_rn(fmaxf(dot, 0.0f), inv_sqrt_d));
        }
    }

    if (lane == 0) {
        out_scores[static_cast<size_t>(qi) * max_pages + p] = total_score;
    }
}

/*
 * Fast decode multi-sequence QSA page scorer (`kTileQ = 4`, VGPR-cached `q_idx`, 0 ULP exact!).
 * Hoists per-query metadata into `__shared__`, caches `q_idx` in 32 scalar VGPRs (0 B LDS, 0 B spill),
 * uses single `page_table` lookup + `float2` load of `pk` across all 4 queries when `same_seq == 1`.
 */
__global__ void __launch_bounds__(256)
qsa_score_multiseq_vgpr4_kernel(const uint8_t* __restrict__ kv_pool_base,
                                K8V4BlockLayoutDev layout,
                                uint32_t qsa_layer_idx,
                                const uint32_t* __restrict__ page_table,
                                const uint32_t* __restrict__ pt_offsets,
                                const uint32_t* __restrict__ seq_of_tok,
                                const float* __restrict__ q_idx,
                                const uint32_t* __restrict__ tok_positions,
                                int n_tokens,
                                int max_pages,
                                int strict_causal,
                                float* __restrict__ out_scores) {
    __shared__ uint32_t s_qpos[4];
    __shared__ uint32_t s_cur_page[4];
    __shared__ uint32_t s_pt_lo[4];
    __shared__ uint32_t s_pt_len[4];
    __shared__ uint32_t s_sparse_mask;
    __shared__ uint32_t s_max_cur_page;
    __shared__ uint32_t s_common_pt_lo;
    __shared__ uint32_t s_common_pt_len;
    __shared__ int s_same_seq;

    const int qi0 = static_cast<int>(blockIdx.y) * 4;
    const int nq = min(4, n_tokens - qi0);
    if (nq <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 4) {
        if (tid < nq) {
            const uint32_t qp = tok_positions[qi0 + tid];
            const uint32_t s = seq_of_tok[qi0 + tid];
            const uint32_t lo = pt_offsets[s];
            const uint32_t len = pt_offsets[s + 1] - lo;
            s_qpos[tid] = qp;
            s_cur_page[tid] = qp >> 2;
            s_pt_lo[tid] = lo;
            s_pt_len[tid] = len;
        } else {
            s_qpos[tid] = 0u;
            s_cur_page[tid] = 0u;
            s_pt_lo[tid] = 0u;
            s_pt_len[tid] = 0u;
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t mask = 0u;
        uint32_t mp = 0u;
        uint32_t c_lo = 0u;
        uint32_t c_len = 0u;
        int same = 1;
        for (int q = 0; q < nq; ++q) {
            const uint32_t qp = s_qpos[q];
            if (qp >= static_cast<uint32_t>(kIdxTopK)) {
                if (mask == 0u) {
                    c_lo = s_pt_lo[q];
                    c_len = s_pt_len[q];
                } else if (s_pt_lo[q] != c_lo || s_pt_len[q] != c_len) {
                    same = 0;
                }
                mask |= (1u << q);
                const uint32_t cp = s_cur_page[q];
                if (cp > mp) mp = cp;
            }
        }
        s_sparse_mask = mask;
        s_max_cur_page = mp;
        s_common_pt_lo = c_lo;
        s_common_pt_len = c_len;
        s_same_seq = same;
    }
    __syncthreads();
    const uint32_t sparse_mask = s_sparse_mask;
    if (sparse_mask == 0u) return;

    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int d0 = 2 * lane;
    const int p_limit = min(max_pages, static_cast<int>(s_max_cur_page) + 1);
    const int p_stride = static_cast<int>(gridDim.x) * 4;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(kIdxD));

    /* Cache all <= 4 queries' 4 heads * 2 dims in 32 pure scalar VGPRs (constant indices -> 0 B spill!). */
    float2 rq[4][kIdxH];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (((sparse_mask >> q) & 1u) != 0u) {
            const float* q_base = q_idx + static_cast<size_t>(qi0 + q) * (kIdxH * kIdxD);
#pragma unroll
            for (int h = 0; h < kIdxH; ++h) {
                rq[q][h] = *reinterpret_cast<const float2*>(q_base + h * kIdxD + d0);
            }
        } else {
#pragma unroll
            for (int h = 0; h < kIdxH; ++h) {
                rq[q][h] = make_float2(0.0f, 0.0f);
            }
        }
    }

    if (s_same_seq != 0) {
        const uint32_t pt_lo = s_common_pt_lo;
        const uint32_t pt_len = s_common_pt_len;
        for (int p = static_cast<int>(blockIdx.x) * 4 + wave; p < p_limit; p += p_stride) {
            const uint32_t up = static_cast<uint32_t>(p);
            bool need_k = false;
            if (up < pt_len) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if (((sparse_mask >> q) & 1u) != 0u) {
                        const uint32_t cp = s_cur_page[q];
                        if (up < cp || (up == cp && (strict_causal == 0 || (s_qpos[q] & 3u) == 3u))) {
                            need_k = true;
                        }
                    }
                }
            }
            float2 kv = make_float2(0.0f, 0.0f);
            if (need_k) {
                const uint32_t hw_page = page_table[pt_lo + up];
                const float* pk = reinterpret_cast<const float*>(
                    kv_pool_base + layout.idx_page_offset_page(hw_page, qsa_layer_idx));
                kv = *reinterpret_cast<const float2*>(pk + d0);
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (((sparse_mask >> q) & 1u) == 0u) continue;
                const uint32_t cp = s_cur_page[q];
                if (up > cp) continue;
                const size_t out_idx = static_cast<size_t>(qi0 + q) * max_pages + up;
                if (up >= pt_len) {
                    if (lane == 0) out_scores[out_idx] = -FLT_MAX;
                    continue;
                }
                if (strict_causal != 0 && up == cp && (s_qpos[q] & 3u) != 3u) {
                    if (lane == 0) out_scores[out_idx] = FLT_MAX;
                    continue;
                }
                float total_score = 0.0f;
#pragma unroll
                for (int h = 0; h < kIdxH; ++h) {
                    const float partial = vega_fadd_rn(vega_fmul_rn(rq[q][h].x, kv.x),
                                                       vega_fmul_rn(rq[q][h].y, kv.y));
                    const float dot = wave64_sum(partial);
                    if (lane == 0) {
                        total_score = vega_fadd_rn(total_score, vega_fmul_rn(fmaxf(dot, 0.0f), inv_sqrt_d));
                    }
                }
                if (lane == 0) out_scores[out_idx] = total_score;
            }
        }
    } else {
        for (int p = static_cast<int>(blockIdx.x) * 4 + wave; p < p_limit; p += p_stride) {
            const uint32_t up = static_cast<uint32_t>(p);
            uint32_t cached_hw = 0xFFFFFFFFu;
            float2 kv = make_float2(0.0f, 0.0f);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (((sparse_mask >> q) & 1u) == 0u) continue;
                const uint32_t cp = s_cur_page[q];
                if (up > cp) continue;
                const size_t out_idx = static_cast<size_t>(qi0 + q) * max_pages + up;
                if (up >= s_pt_len[q]) {
                    if (lane == 0) out_scores[out_idx] = -FLT_MAX;
                    continue;
                }
                if (strict_causal != 0 && up == cp && (s_qpos[q] & 3u) != 3u) {
                    if (lane == 0) out_scores[out_idx] = FLT_MAX;
                    continue;
                }
                const uint32_t hw_page = page_table[s_pt_lo[q] + up];
                if (hw_page != cached_hw) {
                    const float* pk = reinterpret_cast<const float*>(
                        kv_pool_base + layout.idx_page_offset_page(hw_page, qsa_layer_idx));
                    kv = *reinterpret_cast<const float2*>(pk + d0);
                    cached_hw = hw_page;
                }
                float total_score = 0.0f;
#pragma unroll
                for (int h = 0; h < kIdxH; ++h) {
                    const float partial = vega_fadd_rn(vega_fmul_rn(rq[q][h].x, kv.x),
                                                       vega_fmul_rn(rq[q][h].y, kv.y));
                    const float dot = wave64_sum(partial);
                    if (lane == 0) {
                        total_score = vega_fadd_rn(total_score, vega_fmul_rn(fmaxf(dot, 0.0f), inv_sqrt_d));
                    }
                }
                if (lane == 0) out_scores[out_idx] = total_score;
            }
        }
    }
}

/*
 * Fast 8-query LDS-cached multi-sequence QSA page scorer (`n_tok = 5..31` or multi-seq, 0 ULP exact!).
 * Caches all 8 queries in bank-conflict-free `__shared__ float2 s_q[8][4][64]` (16 KiB LDS -> 3 CTAs/CU).
 */
__global__ void __launch_bounds__(256, 3)
qsa_score_multiseq_lds8_kernel(const uint8_t* __restrict__ kv_pool_base,
                               K8V4BlockLayoutDev layout,
                               uint32_t qsa_layer_idx,
                               const uint32_t* __restrict__ page_table,
                               const uint32_t* __restrict__ pt_offsets,
                               const uint32_t* __restrict__ seq_of_tok,
                               const float* __restrict__ q_idx,
                               const uint32_t* __restrict__ tok_positions,
                               int n_tokens,
                               int max_pages,
                               int strict_causal,
                               float* __restrict__ out_scores) {
    __shared__ float2 s_q[8][kIdxH][64]; /* 16 KiB: stride-1 across lane -> 0 LDS bank conflicts */
    __shared__ uint32_t s_qpos[8];
    __shared__ uint32_t s_cur_page[8];
    __shared__ uint32_t s_pt_lo[8];
    __shared__ uint32_t s_pt_len[8];
    __shared__ uint32_t s_sparse_mask;
    __shared__ uint32_t s_max_cur_page;
    __shared__ uint32_t s_common_pt_lo;
    __shared__ uint32_t s_common_pt_len;
    __shared__ int s_same_seq;

    const int qi0 = static_cast<int>(blockIdx.y) * 8;
    const int nq = min(8, n_tokens - qi0);
    if (nq <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int d0 = 2 * lane;

    if (tid < 8) {
        if (tid < nq) {
            const uint32_t qp = tok_positions[qi0 + tid];
            const uint32_t s = seq_of_tok[qi0 + tid];
            const uint32_t lo = pt_offsets[s];
            const uint32_t len = pt_offsets[s + 1] - lo;
            s_qpos[tid] = qp;
            s_cur_page[tid] = qp >> 2;
            s_pt_lo[tid] = lo;
            s_pt_len[tid] = len;
        } else {
            s_qpos[tid] = 0u;
            s_cur_page[tid] = 0u;
            s_pt_lo[tid] = 0u;
            s_pt_len[tid] = 0u;
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t mask = 0u;
        uint32_t mp = 0u;
        uint32_t c_lo = 0u;
        uint32_t c_len = 0u;
        int same = 1;
        for (int q = 0; q < nq; ++q) {
            const uint32_t qp = s_qpos[q];
            if (qp >= static_cast<uint32_t>(kIdxTopK)) {
                if (mask == 0u) {
                    c_lo = s_pt_lo[q];
                    c_len = s_pt_len[q];
                } else if (s_pt_lo[q] != c_lo || s_pt_len[q] != c_len) {
                    same = 0;
                }
                mask |= (1u << q);
                const uint32_t cp = s_cur_page[q];
                if (cp > mp) mp = cp;
            }
        }
        s_sparse_mask = mask;
        s_max_cur_page = mp;
        s_common_pt_lo = c_lo;
        s_common_pt_len = c_len;
        s_same_seq = same;
    }
    __syncthreads();
    const uint32_t sparse_mask = s_sparse_mask;
    if (sparse_mask == 0u) return;

    /* 4 waves load 4 index heads in parallel (at most 8 coalesced float2 loads per thread ONCE!). */
    for (int q = 0; q < nq; ++q) {
        if (((sparse_mask >> q) & 1u) != 0u) {
            const float* qh = q_idx + static_cast<size_t>(qi0 + q) * (kIdxH * kIdxD) + wave * kIdxD;
            s_q[q][wave][lane] = *reinterpret_cast<const float2*>(qh + d0);
        }
    }
    __syncthreads();

    const int p_limit = min(max_pages, static_cast<int>(s_max_cur_page) + 1);
    const int p_stride = static_cast<int>(gridDim.x) * 4;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(kIdxD));

    if (s_same_seq != 0) {
        const uint32_t pt_lo = s_common_pt_lo;
        const uint32_t pt_len = s_common_pt_len;
        for (int p = static_cast<int>(blockIdx.x) * 4 + wave; p < p_limit; p += p_stride) {
            const uint32_t up = static_cast<uint32_t>(p);
            bool need_k = false;
            if (up < pt_len) {
                for (int q = 0; q < nq; ++q) {
                    if (((sparse_mask >> q) & 1u) != 0u) {
                        const uint32_t cp = s_cur_page[q];
                        if (up < cp || (up == cp && (strict_causal == 0 || (s_qpos[q] & 3u) == 3u))) {
                            need_k = true;
                            break;
                        }
                    }
                }
            }
            float2 kv = make_float2(0.0f, 0.0f);
            if (need_k) {
                const uint32_t hw_page = page_table[pt_lo + up];
                const float* pk = reinterpret_cast<const float*>(
                    kv_pool_base + layout.idx_page_offset_page(hw_page, qsa_layer_idx));
                kv = *reinterpret_cast<const float2*>(pk + d0);
            }
            for (int q = 0; q < nq; ++q) {
                if (((sparse_mask >> q) & 1u) == 0u) continue;
                const uint32_t cp = s_cur_page[q];
                if (up > cp) continue;
                const size_t out_idx = static_cast<size_t>(qi0 + q) * max_pages + up;
                if (up >= pt_len) {
                    if (lane == 0) out_scores[out_idx] = -FLT_MAX;
                    continue;
                }
                if (strict_causal != 0 && up == cp && (s_qpos[q] & 3u) != 3u) {
                    if (lane == 0) out_scores[out_idx] = FLT_MAX;
                    continue;
                }
                float total_score = 0.0f;
#pragma unroll
                for (int h = 0; h < kIdxH; ++h) {
                    const float2 qv = s_q[q][h][lane];
                    const float partial = vega_fadd_rn(vega_fmul_rn(qv.x, kv.x), vega_fmul_rn(qv.y, kv.y));
                    const float dot = wave64_sum(partial);
                    if (lane == 0) {
                        total_score = vega_fadd_rn(total_score, vega_fmul_rn(fmaxf(dot, 0.0f), inv_sqrt_d));
                    }
                }
                if (lane == 0) out_scores[out_idx] = total_score;
            }
        }
    } else {
        for (int p = static_cast<int>(blockIdx.x) * 4 + wave; p < p_limit; p += p_stride) {
            const uint32_t up = static_cast<uint32_t>(p);
            uint32_t cached_hw = 0xFFFFFFFFu;
            float2 kv = make_float2(0.0f, 0.0f);
            for (int q = 0; q < nq; ++q) {
                if (((sparse_mask >> q) & 1u) == 0u) continue;
                const uint32_t cp = s_cur_page[q];
                if (up > cp) continue;
                const size_t out_idx = static_cast<size_t>(qi0 + q) * max_pages + up;
                if (up >= s_pt_len[q]) {
                    if (lane == 0) out_scores[out_idx] = -FLT_MAX;
                    continue;
                }
                if (strict_causal != 0 && up == cp && (s_qpos[q] & 3u) != 3u) {
                    if (lane == 0) out_scores[out_idx] = FLT_MAX;
                    continue;
                }
                const uint32_t hw_page = page_table[s_pt_lo[q] + up];
                if (hw_page != cached_hw) {
                    const float* pk = reinterpret_cast<const float*>(
                        kv_pool_base + layout.idx_page_offset_page(hw_page, qsa_layer_idx));
                    kv = *reinterpret_cast<const float2*>(pk + d0);
                    cached_hw = hw_page;
                }
                float total_score = 0.0f;
#pragma unroll
                for (int h = 0; h < kIdxH; ++h) {
                    const float2 qv = s_q[q][h][lane];
                    const float partial = vega_fadd_rn(vega_fmul_rn(qv.x, kv.x), vega_fmul_rn(qv.y, kv.y));
                    const float dot = wave64_sum(partial);
                    if (lane == 0) {
                        total_score = vega_fadd_rn(total_score, vega_fmul_rn(fmaxf(dot, 0.0f), inv_sqrt_d));
                    }
                }
                if (lane == 0) out_scores[out_idx] = total_score;
            }
        }
    }
}

/*
 * 2D-Tiled Exact FP32 QSA Prefill Page Scorer (`BQ = 64`, `BP = 32`, `BK = 16`, `num_seqs == 1 && n_tok >= 32`):
 *   - 4x fewer `idx_pooled` HBM2 reads vs 16-query strips (18.4 KiB LDS -> 3 CTAs/CU = 12 waves/CU).
 *   - Eliminates ALL 61M `wave64_sum` shuffles: 4 adjacent lanes own heads `h = 0..3`, reducing via
 *     zero-VGPR `ds_swizzle` at epilogue (`rel_l2 < 1e-6` vs wave64-tree, 0 fast-math, 0 B spill!).
 *   - Strictly causal early CTA exit (`p0 > s_max_cur_page`) skips half of all page tiles on cold prefill.
 */
__global__ void __launch_bounds__(256, 3)
qsa_score_prefill_tiled_kernel(const uint8_t* __restrict__ kv_pool_base,
                               K8V4BlockLayoutDev layout,
                               uint32_t qsa_layer_idx,
                               const uint32_t* __restrict__ page_table,
                               const uint32_t* __restrict__ pt_offsets,
                               const uint32_t* __restrict__ seq_of_tok,
                               const float* __restrict__ q_idx,
                               const uint32_t* __restrict__ tok_positions,
                               int n_tokens,
                               int max_pages,
                               int strict_causal,
                               float* __restrict__ out_scores) {
    __shared__ float s_q[16][64][4]; /* 16,384 B: 0 bank conflicts on read across wave64! */
    __shared__ float s_k[16][32];    /*  2,048 B: 0 bank conflicts on read across wave64! */
    __shared__ uint32_t s_qpos[64];
    __shared__ uint32_t s_hw_page[32];
    __shared__ uint32_t s_pt_lo;
    __shared__ uint32_t s_pt_len;
    __shared__ uint32_t s_max_cur_page;
    __shared__ int s_any_sparse;

    const int qi0 = static_cast<int>(blockIdx.y) * 64;
    const int p0 = static_cast<int>(blockIdx.x) * 32;
    if (qi0 >= n_tokens || p0 >= max_pages) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 64) {
        const int qi = qi0 + tid;
        const uint32_t qp = (qi < n_tokens) ? tok_positions[qi] : 0u;
        s_qpos[tid] = qp;
        const bool sp = (qi < n_tokens) && (qp >= static_cast<uint32_t>(kIdxTopK));
        const unsigned long long bm = __ballot(sp ? 1 : 0);
        uint32_t mp = sp ? (qp >> 2) : 0u;
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            mp = max(mp, __shfl_xor(mp, off, 64));
        }
        if (tid == 0) {
            const uint32_t s = seq_of_tok[qi0];
            const uint32_t lo = pt_offsets[s];
            s_pt_lo = lo;
            s_pt_len = pt_offsets[s + 1] - lo;
            s_any_sparse = (bm != 0ull) ? 1 : 0;
            s_max_cur_page = mp;
        }
    }
    __syncthreads();
    if (s_any_sparse == 0 || static_cast<uint32_t>(p0) > s_max_cur_page) return;

    const uint32_t pt_lo = s_pt_lo;
    const uint32_t pt_len = s_pt_len;
    const uint32_t max_cp = s_max_cur_page;
    if (tid < 32) {
        const uint32_t p = static_cast<uint32_t>(p0 + tid);
        s_hw_page[tid] = (p < static_cast<uint32_t>(max_pages) && p <= max_cp && p < pt_len)
                             ? page_table[pt_lo + p]
                             : 0xFFFFFFFFu;
    }
    __syncthreads();

    const int h = tid & 3;
    const int gp = (tid >> 2) & 7;
    const int gq = (tid >> 5) & 7;

    float acc[8][4];
#pragma unroll
    for (int tq = 0; tq < 8; ++tq) {
#pragma unroll
        for (int tp = 0; tp < 4; ++tp) {
            acc[tq][tp] = 0.0f;
        }
    }

    const int kv_q = tid & 3;
    const int row_base = tid >> 2; /* 0..63 */
    const int pl_k = tid >> 2;     /* 0..31 for tid < 128 */
    const int kv_k = tid & 3;

    for (int k0 = 0; k0 < kIdxD; k0 += 16) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int qh_row = row_base + r * 64;
            const int ql = qh_row >> 2;
            const int hl = qh_row & 3;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (qi0 + ql < n_tokens) {
                v = *reinterpret_cast<const float4*>(
                    q_idx + (static_cast<size_t>(qi0 + ql) * kIdxH + hl) * kIdxD + k0 + kv_q * 4);
            }
            s_q[kv_q * 4 + 0][ql][hl] = v.x;
            s_q[kv_q * 4 + 1][ql][hl] = v.y;
            s_q[kv_q * 4 + 2][ql][hl] = v.z;
            s_q[kv_q * 4 + 3][ql][hl] = v.w;
        }
        if (tid < 128) {
            const uint32_t hw = s_hw_page[pl_k];
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (hw != 0xFFFFFFFFu) {
                const float* pk = reinterpret_cast<const float*>(
                    kv_pool_base + layout.idx_page_offset_page(hw, qsa_layer_idx));
                v = *reinterpret_cast<const float4*>(pk + k0 + kv_k * 4);
            }
            s_k[kv_k * 4 + 0][pl_k] = v.x;
            s_k[kv_k * 4 + 1][pl_k] = v.y;
            s_k[kv_k * 4 + 2][pl_k] = v.z;
            s_k[kv_k * 4 + 3][pl_k] = v.w;
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float kv0 = s_k[k][gp + 0];
            const float kv1 = s_k[k][gp + 8];
            const float kv2 = s_k[k][gp + 16];
            const float kv3 = s_k[k][gp + 24];
#pragma unroll
            for (int tq = 0; tq < 8; ++tq) {
                const float qv = s_q[k][gq + tq * 8][h];
                acc[tq][0] = fmaf(qv, kv0, acc[tq][0]);
                acc[tq][1] = fmaf(qv, kv1, acc[tq][1]);
                acc[tq][2] = fmaf(qv, kv2, acc[tq][2]);
                acc[tq][3] = fmaf(qv, kv3, acc[tq][3]);
            }
        }
        __syncthreads();
    }

    const float inv_sqrt_d = rsqrtf(static_cast<float>(kIdxD));
#pragma unroll
    for (int tq = 0; tq < 8; ++tq) {
        const int ql = gq + tq * 8;
        const int qi = qi0 + ql;
        const uint32_t qpos = (qi < n_tokens) ? s_qpos[ql] : 0u;
        const bool q_ok = (qi < n_tokens) && (qpos >= static_cast<uint32_t>(kIdxTopK));
        const uint32_t cur_page = qpos >> 2;
#pragma unroll
        for (int tp = 0; tp < 4; ++tp) {
            const float r0 = vega_fmul_rn(fmaxf(acc[tq][tp], 0.0f), inv_sqrt_d);
            const float r1 = vega_ds_swizzle_f32<0x041F>(r0); /* xor 1 */
            const float r2 = vega_ds_swizzle_f32<0x081F>(r0); /* xor 2 */
            const float r3 = vega_ds_swizzle_f32<0x081F>(r1); /* xor 3 */
            if (h == 0 && q_ok) {
                const uint32_t p = static_cast<uint32_t>(p0 + gp + tp * 8);
                if (p < static_cast<uint32_t>(max_pages) && p <= cur_page) {
                    float out_val;
                    if (p >= pt_len) {
                        out_val = -FLT_MAX;
                    } else if (strict_causal != 0 && p == cur_page && (qpos & 3u) != 3u) {
                        out_val = FLT_MAX;
                    } else {
                        out_val = vega_fadd_rn(vega_fadd_rn(vega_fadd_rn(r0, r1), r2), r3);
                    }
                    out_scores[static_cast<size_t>(qi) * max_pages + p] = out_val;
                }
            }
        }
    }
}

/*
 * Deterministic Exact Top-K Page Selection & Cell Emission (`0` diffs).
 *
 * Emits selected logical token cells (`p * 4 + s`, strictly filtered by `cell <= qpos`) into
 * `out_cell_ids[qi * cap ..]` and exact cell count into `out_widths[qi]`.
 *
 * When `n_pages <= top_k_pages`, fast-paths by emitting every causal cell `0..=qpos` directly.
 * Otherwise finds the exact `top_k_pages`-th score threshold via deterministic 28-bit IEEE float
 * radix order-key binary search (zero histogram overflow, zero dynamic scratch spills) and emits
 * top-k pages in ascending page order with deterministic tie-break on lower page ID.
 */
__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) noexcept {
    const float v = f + 0.0f;
    if (!(v == v)) return 0u;
    uint32_t u = __float_as_uint(v);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ uint32_t wave64_sum_u32(uint32_t v) noexcept {
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
    return v;
}

/* Inclusive prefix sum across a wave64; lane 63 holds the wave total. */
__device__ __forceinline__ uint32_t wave64_incl_scan_u32(uint32_t v, int lane) noexcept {
#pragma unroll
    for (int off = 1; off < 64; off <<= 1) {
        const uint32_t prev = __shfl_up(v, off, 64);
        if (lane >= off) v += prev;
    }
    return v;
}

/* Block-wide (256 threads) parallel descending histogram lookup: finds largest `b* in [0, n_bins)`
 * such that `gt = sum_{b > b*} hist[b] < target_k` and `gt + hist[b*] >= target_k`. */
template <int kNBins>
__device__ __forceinline__ void find_radix_bucket_desc(const uint32_t* __restrict__ s_hist,
                                                       uint32_t target_k,
                                                       int tid, int wave, int lane,
                                                       uint32_t* __restrict__ s_wave,
                                                       uint32_t* __restrict__ s_out_bin,
                                                       uint32_t* __restrict__ s_out_gt,
                                                       uint32_t* __restrict__ s_out_cnt) noexcept {
    constexpr int kPerT = kNBins >> 8; /* 8 for 2048, 4 for 1024 */
    const int hi_b = (kNBins - 1) - tid * kPerT;
    uint32_t my_sum = 0u;
#pragma unroll
    for (int k = 0; k < kPerT; ++k) {
        my_sum += s_hist[hi_b - k];
    }
    const uint32_t w_inc = wave64_incl_scan_u32(my_sum, lane);
    if (lane == 63) s_wave[wave] = w_inc;
    __syncthreads();
    uint32_t w_base = 0u;
    if (wave >= 1) w_base += s_wave[0];
    if (wave >= 2) w_base += s_wave[1];
    if (wave >= 3) w_base += s_wave[2];
    const uint32_t incl = w_base + w_inc;
    const uint32_t excl = incl - my_sum;
    if (excl < target_k && incl >= target_k) {
        uint32_t acc = excl;
#pragma unroll
        for (int k = 0; k < kPerT; ++k) {
            const uint32_t b = static_cast<uint32_t>(hi_b - k);
            const uint32_t c = s_hist[b];
            if (acc + c >= target_k) {
                *s_out_bin = b;
                *s_out_gt = acc;
                *s_out_cnt = c;
                break;
            }
            acc += c;
        }
    }
    __syncthreads();
}

__global__ void __launch_bounds__(256)
qsa_topk_select_emit_kernel(const float* __restrict__ scores,
                            const uint32_t* __restrict__ query_positions,
                            int n_queries,
                            int max_pages,
                            int top_k_cells,
                            int32_t* __restrict__ out_cell_ids,
                            int32_t* __restrict__ out_widths) {
    const int qi = static_cast<int>(blockIdx.x);
    if (qi >= n_queries) return;

    constexpr uint32_t kCandCap = 2016u; /* Keeps total LDS <= 16,384 B -> 4 CTAs/CU on gfx906! */
    __shared__ uint32_t s_hist[2048];    /* 8,192 B: 11-bit / 10-bit radix histogram */
    __shared__ uint32_t s_cand[kCandCap];/* 8,064 B: LDS compaction of threshold bucket */
    __shared__ uint32_t s_wave_cnt[2][4];
    __shared__ uint32_t s_take_cnt[2][4];
    __shared__ uint32_t s_cand_cnt;
    __shared__ uint32_t s_found_bin;
    __shared__ uint32_t s_found_gt;
    __shared__ uint32_t s_found_cnt;
    __shared__ uint32_t s_partial_trim;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const uint32_t qpos = query_positions[qi];
    const int cap = top_k_cells + (kTokensPerPage - 1); /* 2051 when top_k_cells == 2048 */
    const int n_valid_pages = min(max_pages, static_cast<int>((qpos >> 2) + 1u));
    const int top_k_pages = max(1, (top_k_cells >> 2) + (((qpos & 3u) != 3u) ? 1 : 0));
    int32_t* dst = out_cell_ids + static_cast<size_t>(qi) * cap;

    /* Fast path: total causal pages fit completely within top_k_pages (no sparsity needed). */
    if (static_cast<int>(qpos + 1u) <= top_k_cells || n_valid_pages <= top_k_pages) {
        const int total_cells = min(cap, static_cast<int>(qpos + 1u));
        for (int c = tid; c < total_cells; c += 256) {
            dst[c] = c;
        }
        if (tid == 0) out_widths[qi] = total_cells;
        return;
    }

    const float* srow = scores + static_cast<size_t>(qi) * max_pages;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(srow) & 15u) == 0u);
    const int n_vec4 = aligned4 ? (n_valid_pages >> 2) : 0;
    const int vec4_end = n_vec4 << 2;

    /* Register-cache ordered score keys when `n_valid_pages <= 1024` (up to 4,096 tokens):
     * 4 explicit scalar VGPRs (0 B spill), zero global re-reads across radix passes + emit! */
    const bool use_reg_cache = (n_valid_pages <= 1024);
    uint32_t rk0 = 0u, rk1 = 0u, rk2 = 0u, rk3 = 0u;
    if (use_reg_cache) {
        if (tid < n_valid_pages)       rk0 = float_to_ordered_u32(srow[tid]);
        if (tid + 256 < n_valid_pages) rk1 = float_to_ordered_u32(srow[tid + 256]);
        if (tid + 512 < n_valid_pages) rk2 = float_to_ordered_u32(srow[tid + 512]);
        if (tid + 768 < n_valid_pages) rk3 = float_to_ordered_u32(srow[tid + 768]);
    }

    /* ============================================================================
     * 3-Pass Exact 11/11/10-bit LDS Radix-Histogram Threshold Finder (0 diffs, 0 B spill):
     *   Replaces 32 global-memory binary search scans (34 total passes at 60k ctx!) with
     *   2-3 vectorized float4 passes (and 0 global reads for passes 2b/3 when bucket <= 2048).
     * ============================================================================ */
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    if (tid == 0) {
        s_cand_cnt = 0u;
        s_partial_trim = 0u;
    }
    __syncthreads();

    /* Pass 1: bits 31..21 (2048 bins). Aggregate exact 0.0f (`0x80000000` -> bin 1024) in VGPRs
     * so common zero-score pages never cause LDS atomic bank contention. */
    uint32_t zero_cnt = 0u;
    if (use_reg_cache) {
        if (tid < n_valid_pages) {
            if (rk0 == 0x80000000u) ++zero_cnt; else atomicAdd(&s_hist[rk0 >> 21], 1u);
        }
        if (tid + 256 < n_valid_pages) {
            if (rk1 == 0x80000000u) ++zero_cnt; else atomicAdd(&s_hist[rk1 >> 21], 1u);
        }
        if (tid + 512 < n_valid_pages) {
            if (rk2 == 0x80000000u) ++zero_cnt; else atomicAdd(&s_hist[rk2 >> 21], 1u);
        }
        if (tid + 768 < n_valid_pages) {
            if (rk3 == 0x80000000u) ++zero_cnt; else atomicAdd(&s_hist[rk3 >> 21], 1u);
        }
    } else {
        const float4* srow4 = reinterpret_cast<const float4*>(srow);
        for (int i = tid; i < n_vec4; i += 256) {
            const float4 v = srow4[i];
            const uint32_t k0 = float_to_ordered_u32(v.x);
            const uint32_t k1 = float_to_ordered_u32(v.y);
            const uint32_t k2 = float_to_ordered_u32(v.z);
            const uint32_t k3 = float_to_ordered_u32(v.w);
            if (k0 == 0x80000000u) ++zero_cnt; else atomicAdd(&s_hist[k0 >> 21], 1u);
            if (k1 == 0x80000000u) ++zero_cnt; else atomicAdd(&s_hist[k1 >> 21], 1u);
            if (k2 == 0x80000000u) ++zero_cnt; else atomicAdd(&s_hist[k2 >> 21], 1u);
            if (k3 == 0x80000000u) ++zero_cnt; else atomicAdd(&s_hist[k3 >> 21], 1u);
        }
        for (int p = vec4_end + tid; p < n_valid_pages; p += 256) {
            const uint32_t k = float_to_ordered_u32(srow[p]);
            if (k == 0x80000000u) ++zero_cnt; else atomicAdd(&s_hist[k >> 21], 1u);
        }
    }
    zero_cnt = wave64_sum_u32(zero_cnt);
    if (lane == 0 && zero_cnt > 0u) atomicAdd(&s_hist[1024], zero_cnt);
    __syncthreads();

    find_radix_bucket_desc<2048>(s_hist, static_cast<uint32_t>(top_k_pages), tid, wave, lane,
                                 s_wave_cnt[0], &s_found_bin, &s_found_gt, &s_found_cnt);
    const uint32_t b0 = s_found_bin;
    const uint32_t gt0 = s_found_gt;
    const uint32_t cnt0 = s_found_cnt;
    const uint32_t rem0 = static_cast<uint32_t>(top_k_pages) - gt0;
    /* Barrier before any branch clears `s_hist` or reuses `s_found_*` (eliminates cross-wave WAR!). */
    __syncthreads();

    uint32_t threshold_key = b0 << 21;
    int ties_left = 0;
    bool all_ge_exact = false;

    if (cnt0 == rem0) {
        /* Exact boundary at bit 21: every key >= (b0 << 21) is taken, 0 ties needed! */
        all_ge_exact = true;
    } else if (cnt0 <= kCandCap) {
        /* Fast path (99.9% of queries): compact the <= kCandCap keys in bucket `b0` into LDS once,
         * then finish passes 2 (bits 20..10) and 3 (bits 9..0) purely in LDS (0 global reads!). */
        const auto collect_b0 = [&](uint32_t key, bool valid) __attribute__((always_inline)) {
            const bool match = valid && ((key >> 21) == b0);
            const unsigned long long mask = __ballot(match ? 1 : 0);
            const uint32_t w_cnt = static_cast<uint32_t>(__popcll(mask));
            if (w_cnt == 0u) return;
            uint32_t w_off = 0u;
            if (lane == 0) w_off = atomicAdd(&s_cand_cnt, w_cnt);
            w_off = __shfl(w_off, 0, 64);
            if (match) {
                const uint32_t pos = w_off + static_cast<uint32_t>(__popcll(mask & ((1ull << lane) - 1ull)));
                if (pos < kCandCap) s_cand[pos] = key;
            }
        };
        if (use_reg_cache) {
            collect_b0(rk0, tid < n_valid_pages);
            collect_b0(rk1, tid + 256 < n_valid_pages);
            collect_b0(rk2, tid + 512 < n_valid_pages);
            collect_b0(rk3, tid + 768 < n_valid_pages);
        } else {
            const float4* srow4 = reinterpret_cast<const float4*>(srow);
            const int n_vec4_iters = (n_vec4 + 255) >> 8;
            for (int it = 0; it < n_vec4_iters; ++it) {
                const int i = it * 256 + tid;
                const bool ok = (i < n_vec4);
                float4 v = ok ? srow4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                collect_b0(ok ? float_to_ordered_u32(v.x) : 0u, ok);
                collect_b0(ok ? float_to_ordered_u32(v.y) : 0u, ok);
                collect_b0(ok ? float_to_ordered_u32(v.z) : 0u, ok);
                collect_b0(ok ? float_to_ordered_u32(v.w) : 0u, ok);
            }
            const int rem_tail = n_valid_pages - vec4_end;
            const int tail_iters = (rem_tail + 255) >> 8;
            for (int it = 0; it < tail_iters; ++it) {
                const int p = vec4_end + it * 256 + tid;
                const bool ok = (p < n_valid_pages);
                collect_b0(ok ? float_to_ordered_u32(srow[p]) : 0u, ok);
            }
        }
        __syncthreads();

        const uint32_t n_cand = min(s_cand_cnt, kCandCap);
        for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
        __syncthreads();
        for (uint32_t i = static_cast<uint32_t>(tid); i < n_cand; i += 256u) {
            atomicAdd(&s_hist[(s_cand[i] >> 10) & 0x7FFu], 1u);
        }
        __syncthreads();

        find_radix_bucket_desc<2048>(s_hist, rem0, tid, wave, lane,
                                     s_wave_cnt[0], &s_found_bin, &s_found_gt, &s_found_cnt);
        const uint32_t b1 = s_found_bin;
        const uint32_t gt1 = s_found_gt;
        const uint32_t cnt1 = s_found_cnt;
        const uint32_t rem1 = rem0 - gt1;
        __syncthreads();

        if (cnt1 == rem1) {
            threshold_key = (b0 << 21) | (b1 << 10);
            all_ge_exact = true;
        } else {
            for (int i = tid; i < 1024; i += 256) s_hist[i] = 0u;
            __syncthreads();
            const uint32_t pref22 = (b0 << 11) | b1;
            for (uint32_t i = static_cast<uint32_t>(tid); i < n_cand; i += 256u) {
                const uint32_t k = s_cand[i];
                if ((k >> 10) == pref22) {
                    atomicAdd(&s_hist[k & 0x3FFu], 1u);
                }
            }
            __syncthreads();

            find_radix_bucket_desc<1024>(s_hist, rem1, tid, wave, lane,
                                         s_wave_cnt[0], &s_found_bin, &s_found_gt, &s_found_cnt);
            const uint32_t b2 = s_found_bin;
            const uint32_t gt2 = s_found_gt;
            threshold_key = (b0 << 21) | (b1 << 10) | b2;
            const uint32_t strict_gt = gt0 + gt1 + gt2;
            ties_left = max(0, top_k_pages - static_cast<int>(strict_gt));
        }
    } else {
        /* Large-bucket fallback (cnt0 > kCandCap, e.g., massive tie plateau or all-zero scores):
         * histogram bits 20..10 directly from global memory (aggregating bin 0 in VGPRs). */
        for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
        __syncthreads();

        uint32_t z1_cnt = 0u;
        const float4* srow4 = reinterpret_cast<const float4*>(srow);
        for (int i = tid; i < n_vec4; i += 256) {
            const float4 v = srow4[i];
            const uint32_t ks[4] = {
                float_to_ordered_u32(v.x), float_to_ordered_u32(v.y),
                float_to_ordered_u32(v.z), float_to_ordered_u32(v.w)
            };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if ((ks[j] >> 21) == b0) {
                    const uint32_t bin = (ks[j] >> 10) & 0x7FFu;
                    if (bin == 0u) ++z1_cnt;
                    else atomicAdd(&s_hist[bin], 1u);
                }
            }
        }
        for (int p = vec4_end + tid; p < n_valid_pages; p += 256) {
            const uint32_t k = float_to_ordered_u32(srow[p]);
            if ((k >> 21) == b0) {
                const uint32_t bin = (k >> 10) & 0x7FFu;
                if (bin == 0u) ++z1_cnt;
                else atomicAdd(&s_hist[bin], 1u);
            }
        }
        z1_cnt = wave64_sum_u32(z1_cnt);
        if (lane == 0 && z1_cnt > 0u) atomicAdd(&s_hist[0], z1_cnt);
        __syncthreads();

        find_radix_bucket_desc<2048>(s_hist, rem0, tid, wave, lane,
                                     s_wave_cnt[0], &s_found_bin, &s_found_gt, &s_found_cnt);
        const uint32_t b1 = s_found_bin;
        const uint32_t gt1 = s_found_gt;
        const uint32_t cnt1 = s_found_cnt;
        const uint32_t rem1 = rem0 - gt1;
        __syncthreads();

        if (cnt1 == rem1) {
            threshold_key = (b0 << 21) | (b1 << 10);
            all_ge_exact = true;
        } else {
            for (int i = tid; i < 1024; i += 256) s_hist[i] = 0u;
            __syncthreads();

            const uint32_t pref22 = (b0 << 11) | b1;
            uint32_t z2_cnt = 0u;
            for (int i = tid; i < n_vec4; i += 256) {
                const float4 v = srow4[i];
                const uint32_t ks[4] = {
                    float_to_ordered_u32(v.x), float_to_ordered_u32(v.y),
                    float_to_ordered_u32(v.z), float_to_ordered_u32(v.w)
                };
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if ((ks[j] >> 10) == pref22) {
                        const uint32_t bin = ks[j] & 0x3FFu;
                        if (bin == 0u) ++z2_cnt;
                        else atomicAdd(&s_hist[bin], 1u);
                    }
                }
            }
            for (int p = vec4_end + tid; p < n_valid_pages; p += 256) {
                const uint32_t k = float_to_ordered_u32(srow[p]);
                if ((k >> 10) == pref22) {
                    const uint32_t bin = k & 0x3FFu;
                    if (bin == 0u) ++z2_cnt;
                    else atomicAdd(&s_hist[bin], 1u);
                }
            }
            z2_cnt = wave64_sum_u32(z2_cnt);
            if (lane == 0 && z2_cnt > 0u) atomicAdd(&s_hist[0], z2_cnt);
            __syncthreads();

            find_radix_bucket_desc<1024>(s_hist, rem1, tid, wave, lane,
                                         s_wave_cnt[0], &s_found_bin, &s_found_gt, &s_found_cnt);
            const uint32_t b2 = s_found_bin;
            const uint32_t gt2 = s_found_gt;
            threshold_key = (b0 << 21) | (b1 << 10) | b2;
            const uint32_t strict_gt = gt0 + gt1 + gt2;
            ties_left = max(0, top_k_pages - static_cast<int>(strict_gt));
        }
    }

    /* Ensure all threads finished reading `s_wave_cnt[0]` before emit reuses ping-pong scratch. */
    __syncthreads();

    /* Deterministic ascending page emission (0 diffs!). */
    uint32_t emit_cursor = 0u;
    const uint32_t target_cells_emit = static_cast<uint32_t>(top_k_pages) * 4u;
    const uint32_t cur_page = qpos >> 2;
    const uint32_t partial_trim_val = 3u - (qpos & 3u);

    if (use_reg_cache) {
        int iter = 0;
        for (int p0 = 0; p0 < n_valid_pages; p0 += 256, ++iter) {
            const int bank = iter & 1;
            const int p = p0 + tid;
            bool is_gt = false;
            bool is_tie = false;
            if (p < n_valid_pages) {
                const uint32_t key = (iter == 0) ? rk0 : (iter == 1 ? rk1 : (iter == 2 ? rk2 : rk3));
                if (all_ge_exact) {
                    is_gt = (key >= threshold_key);
                } else if (key > threshold_key) {
                    is_gt = true;
                } else if (key == threshold_key) {
                    is_tie = true;
                }
            }

            bool take = is_gt;
            if (!all_ge_exact && ties_left > 0) {
                const unsigned long long tie_mask = __ballot(is_tie ? 1 : 0);
                if (lane == 0) s_wave_cnt[bank][wave] = static_cast<uint32_t>(__popcll(tie_mask));
                __syncthreads();

                uint32_t ties_before_wave = 0u;
                if (wave >= 1) ties_before_wave += s_wave_cnt[bank][0];
                if (wave >= 2) ties_before_wave += s_wave_cnt[bank][1];
                if (wave >= 3) ties_before_wave += s_wave_cnt[bank][2];
                const int wave_ties_left = max(0, ties_left - static_cast<int>(ties_before_wave));
                const int tie_rank_in_wave = __popcll(tie_mask & ((1ull << lane) - 1ull));
                take = is_gt || (is_tie && tie_rank_in_wave < wave_ties_left);
                const uint32_t total_ties_iter = s_wave_cnt[bank][0] + s_wave_cnt[bank][1]
                                               + s_wave_cnt[bank][2] + s_wave_cnt[bank][3];
                ties_left = max(0, ties_left - static_cast<int>(total_ties_iter));
            }

            const unsigned long long take_mask = __ballot(take ? 1 : 0);
            if (lane == 0) s_take_cnt[bank][wave] = static_cast<uint32_t>(__popcll(take_mask));
            __syncthreads();

            uint32_t taken_before_wave = 0u;
            if (wave >= 1) taken_before_wave += s_take_cnt[bank][0];
            if (wave >= 2) taken_before_wave += s_take_cnt[bank][1];
            if (wave >= 3) taken_before_wave += s_take_cnt[bank][2];
            const uint32_t total_taken = s_take_cnt[bank][0] + s_take_cnt[bank][1]
                                       + s_take_cnt[bank][2] + s_take_cnt[bank][3];

            if (take) {
                const uint32_t rank = taken_before_wave + static_cast<uint32_t>(__popcll(take_mask & ((1ull << lane) - 1ull)));
                const uint32_t base_cell = static_cast<uint32_t>(p) << 2;
                const uint32_t cur_out = emit_cursor + rank * 4u;
#pragma unroll
                for (uint32_t s = 0; s < 4u; ++s) {
                    const uint32_t c = base_cell + s;
                    if (c <= qpos && static_cast<int>(cur_out + s) < cap) {
                        dst[cur_out + s] = static_cast<int32_t>(c);
                    }
                }
                if (static_cast<uint32_t>(p) == cur_page) {
                    s_partial_trim = partial_trim_val;
                }
            }
            emit_cursor += total_taken * 4u;
            if (emit_cursor >= target_cells_emit) break;
        }
    } else {
        /* Vectorized 4 pages/thread (1024 pages/iter) strictly-ascending emission:
         * 4x fewer iterations & 4-8x fewer barriers than 1 page/thread, skips tie scan once ties_left==0! */
        int iter = 0;
        for (int p0 = 0; p0 < n_valid_pages; p0 += 1024, ++iter) {
            const int bank = iter & 1;
            const int base_p = p0 + (tid << 2);
            uint32_t gt4 = 0u;
            uint32_t tie4 = 0u;
            if (aligned4 && base_p + 3 < n_valid_pages) {
                const float4 v = *reinterpret_cast<const float4*>(srow + base_p);
                const uint32_t ks[4] = {
                    float_to_ordered_u32(v.x), float_to_ordered_u32(v.y),
                    float_to_ordered_u32(v.z), float_to_ordered_u32(v.w)
                };
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (all_ge_exact) {
                        if (ks[j] >= threshold_key) gt4 |= (1u << j);
                    } else if (ks[j] > threshold_key) {
                        gt4 |= (1u << j);
                    } else if (ks[j] == threshold_key) {
                        tie4 |= (1u << j);
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int p = base_p + j;
                    if (p < n_valid_pages) {
                        const uint32_t key = float_to_ordered_u32(srow[p]);
                        if (all_ge_exact) {
                            if (key >= threshold_key) gt4 |= (1u << j);
                        } else if (key > threshold_key) {
                            gt4 |= (1u << j);
                        } else if (key == threshold_key) {
                            tie4 |= (1u << j);
                        }
                    }
                }
            }

            uint32_t take4 = gt4;
            if (!all_ge_exact && ties_left > 0) {
                const uint32_t my_ties = static_cast<uint32_t>(__popc(tie4));
                const uint32_t w_tie_inc = wave64_incl_scan_u32(my_ties, lane);
                if (lane == 63) s_wave_cnt[bank][wave] = w_tie_inc;
                __syncthreads();
                uint32_t w_tie_base = 0u;
                if (wave >= 1) w_tie_base += s_wave_cnt[bank][0];
                if (wave >= 2) w_tie_base += s_wave_cnt[bank][1];
                if (wave >= 3) w_tie_base += s_wave_cnt[bank][2];
                const uint32_t tie_excl = w_tie_base + w_tie_inc - my_ties;
                if (tie4 != 0u) {
                    int rem_t = ties_left - static_cast<int>(tie_excl);
                    if (rem_t > 0) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (((tie4 >> j) & 1u) != 0u && rem_t > 0) {
                                take4 |= (1u << j);
                                --rem_t;
                            }
                        }
                    }
                }
                const uint32_t total_ties_iter = s_wave_cnt[bank][0] + s_wave_cnt[bank][1]
                                               + s_wave_cnt[bank][2] + s_wave_cnt[bank][3];
                ties_left = max(0, ties_left - static_cast<int>(total_ties_iter));
            }

            const uint32_t my_take = static_cast<uint32_t>(__popc(take4));
            const uint32_t w_take_inc = wave64_incl_scan_u32(my_take, lane);
            if (lane == 63) s_take_cnt[bank][wave] = w_take_inc;
            __syncthreads();

            uint32_t w_take_base = 0u;
            if (wave >= 1) w_take_base += s_take_cnt[bank][0];
            if (wave >= 2) w_take_base += s_take_cnt[bank][1];
            if (wave >= 3) w_take_base += s_take_cnt[bank][2];
            const uint32_t total_taken = s_take_cnt[bank][0] + s_take_cnt[bank][1]
                                       + s_take_cnt[bank][2] + s_take_cnt[bank][3];

            if (take4 != 0u) {
                uint32_t rank = w_take_base + w_take_inc - my_take;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (((take4 >> j) & 1u) != 0u) {
                        const uint32_t p = static_cast<uint32_t>(base_p + j);
                        const uint32_t base_cell = p << 2;
                        const uint32_t cur_out = emit_cursor + rank * 4u;
#pragma unroll
                        for (uint32_t s = 0; s < 4u; ++s) {
                            const uint32_t c = base_cell + s;
                            if (c <= qpos && static_cast<int>(cur_out + s) < cap) {
                                dst[cur_out + s] = static_cast<int32_t>(c);
                            }
                        }
                        if (p == cur_page) {
                            s_partial_trim = partial_trim_val;
                        }
                        ++rank;
                    }
                }
            }
            emit_cursor += total_taken * 4u;
            if (emit_cursor >= target_cells_emit) break;
        }
    }

    __syncthreads();
    if (tid == 0) {
        const uint32_t final_width = (emit_cursor >= s_partial_trim) ? (emit_cursor - s_partial_trim) : 0u;
        out_widths[qi] = static_cast<int32_t>(min(static_cast<uint32_t>(cap), final_width));
    }
}

/* Helper: load 8 consecutive FP32 values of K (INT8 group=64) from unified `K8V4BlockLayoutDev`. */
__device__ __forceinline__ void load8_k8_paged(const uint8_t* kv_pool_base,
                                               const K8V4BlockLayoutDev& layout,
                                               uint32_t qsa_layer_idx,
                                               uint32_t hw_page,
                                               uint32_t slot_in_page,
                                               int kvh,
                                               int d0,
                                               float (&out)[8]) noexcept {
    const int elem = kvh * kHd + d0;
    const int grp = elem >> 6;
    const int off = elem & 63;
    const uint8_t* base = kv_pool_base
                        + layout.k_row_offset_page(hw_page, qsa_layer_idx, slot_in_page)
                        + static_cast<size_t>(grp) * kK8GroupBytes;
    const uint16_t d16 = static_cast<uint16_t>(base[0] | (static_cast<uint16_t>(base[1]) << 8));
    const float sc = f32_from_f16(d16);
    const int8_t* qs = reinterpret_cast<const int8_t*>(base + 2 + off);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = static_cast<float>(qs[i]) * sc;
    }
}

/* Helper: load 1 FP32 value of FWHT-rotated V (Q4_0 group=32) from unified `K8V4BlockLayoutDev`. */
__device__ __forceinline__ float load1_v4_paged(const uint8_t* kv_pool_base,
                                                const K8V4BlockLayoutDev& layout,
                                                uint32_t qsa_layer_idx,
                                                uint32_t hw_page,
                                                uint32_t slot_in_page,
                                                int kvh,
                                                int d) noexcept {
    const int elem = kvh * kHd + d;
    const int blk = elem >> 5;
    const int off = elem & 31;
    const uint8_t* base = kv_pool_base
                        + layout.v_row_offset_page(hw_page, qsa_layer_idx, slot_in_page)
                        + static_cast<size_t>(blk) * kV4GroupBytes;
    const uint16_t d16 = static_cast<uint16_t>(base[0] | (static_cast<uint16_t>(base[1]) << 8));
    const float sc = f32_from_f16(d16);
    const uint8_t byte = base[2 + (off & 15)];
    const int nib = (off < 16) ? (byte & 0x0F) : (byte >> 4);
    return static_cast<float>(nib - 8) * sc;
}

/*
 * Wave64 Split-Chunk Paged Decode Attention (`K8V4BlockLayoutDev`).
 * Grid = dim3(n_chunks, kKvHeads, n_queries), Block = 256 threads (8 subwave32s = 4 wave64s).
 */
__global__ void __launch_bounds__(256)
qsa_decode_chunk_paged_kernel(const float* __restrict__ q,
                              const uint8_t* __restrict__ kv_pool_base,
                              K8V4BlockLayoutDev layout,
                              uint32_t qsa_layer_idx,
                              const uint32_t* __restrict__ page_table,
                              const int32_t* __restrict__ cell_ids,
                              const int32_t* __restrict__ widths,
                              int n_chunks,
                              int cap,
                              float scale,
                              float* __restrict__ part_acc,
                              float* __restrict__ part_m,
                              float* __restrict__ part_l) {
    __shared__ __align__(16) float sq[kGqa][kHd];
    __shared__ float sp[kGqa][kAttnChunk];
    __shared__ uint32_t shw_page[kAttnChunk];
    __shared__ uint8_t sslot[kAttnChunk];

    const int chunk = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int qi = static_cast<int>(blockIdx.z);
    const int t = static_cast<int>(threadIdx.x);
    const int lane32 = t & 31;
    const int warp32 = t >> 5; /* 0..7 */

    const int n_ids = widths[qi];
    const int c0 = chunk * kAttnChunk;
    const int n_here = min(kAttnChunk, n_ids - c0);
    const size_t chunk_slot = (static_cast<size_t>(qi) * kKvHeads + kvh) * n_chunks + chunk;

    if (n_here <= 0) {
        if (t < kGqa) {
            part_m[chunk_slot * kGqa + t] = -FLT_MAX;
            part_l[chunk_slot * kGqa + t] = 0.0f;
        }
        return;
    }

    const float* q_row = q + (static_cast<size_t>(qi) * (kKvHeads * kGqa) + kvh * kGqa) * kHd;
    for (int i = t; i < kGqa * kHd; i += 256) {
        sq[i / kHd][i % kHd] = q_row[i];
    }
    if (t < kAttnChunk) {
        if (t < n_here) {
            const int cell = cell_ids[static_cast<size_t>(qi) * cap + c0 + t];
            shw_page[t] = page_table[cell >> 2];
            sslot[t] = static_cast<uint8_t>(cell & 3);
        } else {
            shw_page[t] = 0xFFFFFFFFu;
            sslot[t] = 0;
        }
    }
    __syncthreads();

    /* Score all `n_here` cells across all 12 query heads: 8 warps32 × 8 iterations = 64 cells. */
    for (int c = warp32; c < n_here; c += 8) {
        const uint32_t hwp = shw_page[c];
        const uint32_t sl = sslot[c];
        float kv[8];
        load8_k8_paged(kv_pool_base, layout, qsa_layer_idx, hwp, sl, kvh, lane32 * 8, kv);
#pragma unroll
        for (int h = 0; h < kGqa; ++h) {
            float dot = 0.0f;
            const float* qh = sq[h] + lane32 * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) dot = fmaf(qh[j], kv[j], dot);
            dot = subwave32_sum(dot);
            if (lane32 == 0) sp[h][c] = dot * scale;
        }
    }
    __syncthreads();

    /* Per-head softmax over `n_here` cells (1 wave64 handles 1 head? First 12 subwave32s / loop over 12 heads). */
    for (int h = static_cast<int>(t >> 6); h < kGqa; h += 4) {
        const int l64 = t & 63;
        const float sc = (l64 < n_here) ? sp[h][l64] : -FLT_MAX;
        const float m = wave64_max(sc);
        const float w = (l64 < n_here) ? expf(sc - m) : 0.0f;
        const float l = wave64_sum(w);
        if (l64 < n_here) sp[h][l64] = w;
        if (l64 == 0) {
            part_m[chunk_slot * kGqa + h] = m;
            part_l[chunk_slot * kGqa + h] = l;
        }
    }
    __syncthreads();

    /* Value accumulation: 256 threads own 1 dimension `d = t` across all 12 query heads! */
    float acc[kGqa];
#pragma unroll
    for (int h = 0; h < kGqa; ++h) acc[h] = 0.0f;

    for (int c = 0; c < n_here; ++c) {
        const float v = load1_v4_paged(kv_pool_base, layout, qsa_layer_idx, shw_page[c], sslot[c], kvh, t);
#pragma unroll
        for (int h = 0; h < kGqa; ++h) {
            acc[h] = fmaf(sp[h][c], v, acc[h]);
        }
    }

    float* out_acc = part_acc + chunk_slot * (kGqa * kHd);
#pragma unroll
    for (int h = 0; h < kGqa; ++h) {
        out_acc[h * kHd + t] = acc[h];
    }
}

/* Merge partial online-softmax chunks across `n_chunks` into `out_attn[qi, kvh*12 + h, d]`. */
__global__ void __launch_bounds__(256)
qsa_decode_merge_kernel(const float* __restrict__ part_acc,
                        const float* __restrict__ part_m,
                        const float* __restrict__ part_l,
                        int n_chunks,
                        float* __restrict__ out_attn) {
    const int head_global = static_cast<int>(blockIdx.x); /* 0..23 */
    const int qi = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x); /* 0..255 */
    const int kvh = head_global / kGqa;
    const int h = head_global % kGqa;

    const size_t base_slot = (static_cast<size_t>(qi) * kKvHeads + kvh) * n_chunks;
    float m_max = -FLT_MAX;
    for (int c = 0; c < n_chunks; ++c) {
        m_max = fmaxf(m_max, part_m[(base_slot + c) * kGqa + h]);
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const float mc = part_m[(base_slot + c) * kGqa + h];
        const float lc = part_l[(base_slot + c) * kGqa + h];
        if (lc > 0.0f) {
            const float corr = expf(mc - m_max);
            l_sum = fmaf(lc, corr, l_sum);
            acc = fmaf(part_acc[(base_slot + c) * (kGqa * kHd) + h * kHd + d], corr, acc);
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    out_attn[(static_cast<size_t>(qi) * (kKvHeads * kGqa) + head_global) * kHd + d] = acc * inv_l;
}

/*
 * Online-Softmax Paged Prompt Attention (single-pass, zero scratch, unified K8V4).
 * Grid = dim3(kKvHeads, n_queries), Block = 256 threads.
 */
__global__ void __launch_bounds__(256)
qsa_prompt_attn_grouped_paged_kernel(const float* __restrict__ q,
                                     const uint8_t* __restrict__ kv_pool_base,
                                     K8V4BlockLayoutDev layout,
                                     uint32_t qsa_layer_idx,
                                     const uint32_t* __restrict__ page_table,
                                     const int32_t* __restrict__ cell_ids,
                                     const int32_t* __restrict__ widths,
                                     int cap,
                                     float scale,
                                     float* __restrict__ out_attn) {
    __shared__ __align__(16) float sq[kGqa][kHd];
    __shared__ float sp[kGqa][kAttnChunk];
    __shared__ float sm[kGqa];
    __shared__ float sl[kGqa];
    __shared__ float scorr[kGqa];
    __shared__ uint32_t shw_page[kAttnChunk];
    __shared__ uint8_t sslot[kAttnChunk];

    const int kvh = static_cast<int>(blockIdx.x);
    const int qi = static_cast<int>(blockIdx.y);
    const int t = static_cast<int>(threadIdx.x);
    const int lane32 = t & 31;
    const int warp32 = t >> 5;
    const int n_ids = widths[qi];

    const float* q_row = q + (static_cast<size_t>(qi) * (kKvHeads * kGqa) + kvh * kGqa) * kHd;
    for (int i = t; i < kGqa * kHd; i += 256) {
        sq[i / kHd][i % kHd] = q_row[i];
    }
    if (t < kGqa) {
        sm[t] = -FLT_MAX;
        sl[t] = 0.0f;
    }
    float acc[kGqa];
#pragma unroll
    for (int h = 0; h < kGqa; ++h) acc[h] = 0.0f;
    __syncthreads();

    for (int c0 = 0; c0 < n_ids; c0 += kAttnChunk) {
        const int n_here = min(kAttnChunk, n_ids - c0);
        if (t < kAttnChunk) {
            if (t < n_here) {
                const int cell = cell_ids[static_cast<size_t>(qi) * cap + c0 + t];
                shw_page[t] = page_table[cell >> 2];
                sslot[t] = static_cast<uint8_t>(cell & 3);
            } else {
                shw_page[t] = 0xFFFFFFFFu;
                sslot[t] = 0;
            }
        }
        __syncthreads();

        for (int c = warp32; c < n_here; c += 8) {
            float kv[8];
            load8_k8_paged(kv_pool_base, layout, qsa_layer_idx, shw_page[c], sslot[c], kvh, lane32 * 8, kv);
#pragma unroll
            for (int h = 0; h < kGqa; ++h) {
                float dot = 0.0f;
                const float* qh = sq[h] + lane32 * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) dot = fmaf(qh[j], kv[j], dot);
                dot = subwave32_sum(dot);
                if (lane32 == 0) sp[h][c] = dot * scale;
            }
        }
        __syncthreads();

        /* Online softmax update for each head in `0..kGqa`. */
        for (int h = static_cast<int>(t >> 6); h < kGqa; h += 4) {
            const int l64 = t & 63;
            const float sc = (l64 < n_here) ? sp[h][l64] : -FLT_MAX;
            const float chunk_m = wave64_max(sc);
            const float old_m = sm[h];
            const float new_m = fmaxf(old_m, chunk_m);
            const float corr = (old_m > -1e30f) ? expf(old_m - new_m) : 0.0f;
            const float w = (l64 < n_here) ? expf(sc - new_m) : 0.0f;
            const float chunk_l = wave64_sum(w);
            if (l64 < n_here) sp[h][l64] = w;
            if (l64 == 0) {
                sm[h] = new_m;
                sl[h] = fmaf(sl[h], corr, chunk_l);
                scorr[h] = corr;
            }
        }
        __syncthreads();

#pragma unroll
        for (int h = 0; h < kGqa; ++h) {
            acc[h] *= scorr[h];
        }
        for (int c = 0; c < n_here; ++c) {
            const float v = load1_v4_paged(kv_pool_base, layout, qsa_layer_idx, shw_page[c], sslot[c], kvh, t);
#pragma unroll
            for (int h = 0; h < kGqa; ++h) {
                acc[h] = fmaf(sp[h][c], v, acc[h]);
            }
        }
        __syncthreads();
    }

    float* out_row = out_attn + (static_cast<size_t>(qi) * (kKvHeads * kGqa) + kvh * kGqa) * kHd;
#pragma unroll
    for (int h = 0; h < kGqa; ++h) {
        const float inv_l = (sl[h] > 0.0f) ? (1.0f / sl[h]) : 0.0f;
        out_row[h * kHd + t] = acc[h] * inv_l;
    }
}

/* Separate full IEEE sigmoid attention output gate (`FUSE_EPILOGUE=0` for strict parity). */
__global__ void __launch_bounds__(256)
qsa_gate_attn_kernel(const float* __restrict__ attn_in,
                     const float* __restrict__ gate_logits,
                     float* __restrict__ out,
                     int64_t n_elems) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n_elems) return;
    const double g = static_cast<double>(gate_logits[i]);
    const float sig = static_cast<float>(1.0 / (1.0 + exp(-g)));
    out[i] = vega_fmul_rn(attn_in[i], sig);
}

/* Fused IEEE FP64 sigmoid QSA gate + Q8_1 quantization (0 ULP exact to separate gate + quantize!). */
__global__ void __launch_bounds__(256)
qsa_gate_quantize_q8_1_kernel(const float* __restrict__ attn_in,
                              const float* __restrict__ gate_logits,
                              block_q8_1* __restrict__ out_q8,
                              int64_t n_elems) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n_elems) return;
    const double g = static_cast<double>(gate_logits[i]);
    const float sig = static_cast<float>(1.0 / (1.0 + exp(-g)));
    const float xi = vega_fmul_rn(attn_in[i], sig);
    const float amax = subwave32_max(fabsf(xi));
    const float sum = subwave32_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);
    const int64_t ib = i >> 5;
    const int lane = static_cast<int>(i & 31);
    out_q8[ib].qs[lane] = q8_1_quant(xi, d, amax);
    if (lane == 0) out_q8[ib].ds = q8_1_ds(d, sum);
}

/*
 * Fused 256-point orthonormal FWHT + IEEE FP64 sigmoid gate + Q8_1 quantization (`128` threads/row):
 *   - Eliminates writing & re-reading `qsa_attn` (6144 floats/tok) and cuts 12 launches/step!
 *   - 0 ULP bitwise exact to `fwht256_kernel` + `qsa_gate_quantize_q8_1_kernel`!
 */
__global__ void __launch_bounds__(128)
qsa_fwht256_gate_quantize_q8_1_kernel(const float* __restrict__ attn_in,
                                      const float* __restrict__ gate_logits,
                                      block_q8_1* __restrict__ out_q8,
                                      int64_t n_rows) {
    __shared__ float s[256];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= n_rows) return;

    const int t = static_cast<int>(threadIdx.x); /* 0..127 = 4 subwaves of 32 */
    const float* r_in = attn_in + row * 256;
    const float* g_in = gate_logits + row * 256;
    s[t] = r_in[t];
    s[t + 128] = r_in[t + 128];
    __syncthreads();

#pragma unroll
    for (int step = 1; step < 256; step <<= 1) {
        const int block = t / step;
        const int idx_in = t % step;
        const int i0 = block * (2 * step) + idx_in;
        const int i1 = i0 + step;
        const float a = s[i0];
        const float b = s[i1];
        __syncthreads();
        s[i0] = vega_fadd_rn(a, b);
        s[i1] = vega_fsub_rn(a, b);
        __syncthreads();
    }

    constexpr float kNorm = 0.0625f;
    const int sw = t >> 5;   /* 0..3 */
    const int lane = t & 31; /* 0..31 */
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int idx = t + half * 128;
        const float fw = vega_fmul_rn(s[idx], kNorm);
        const double g = static_cast<double>(g_in[idx]);
        const float sig = static_cast<float>(1.0 / (1.0 + exp(-g)));
        const float xi = vega_fmul_rn(fw, sig);
        const float amax = subwave32_max(fabsf(xi));
        const float sum = subwave32_sum(xi);
        const float d = q8_1_finite(amax / 127.0f);
        const int64_t ib = row * 8 + half * 4 + sw;
        out_q8[ib].qs[lane] = q8_1_quant(xi, d, amax);
        if (lane == 0) out_q8[ib].ds = q8_1_ds(d, sum);
    }
}

struct FlashQsaParams {
    const float* q;
    const uint8_t* k_layer_base;
    const uint8_t* v_layer_base;
    const uint32_t* page_table;
    const uint32_t* pt_offsets;
    const uint32_t* seq_of_tok;
    const uint32_t* tok_positions;
    const int32_t* cell_ids;
    const int32_t* widths;
    float* out_attn;
    uint32_t block_bytes;
    uint32_t k_row_bytes;
    uint32_t v_row_bytes;
    int n_tokens;
    int cap;
    float scale;
    int dense_only;
};

/*
 * Query-Grouped Flash-QSA (`BQ = 8` queries x `BH = 4` GQA heads, `kTile = 16`, 512 threads = 8 wave64s):
 *   - 1 wave64 per query `b ∈ 0..7`; each lane owns 4 dims `{lane, lane+64, lane+128, lane+192}` (0 LDS bank conflicts!).
 *   - Exact IEEE FP32 `Q` (`16 VGPRs`) and `acc` (`16 VGPRs`) -> `rel_l2 < 1e-6`, 0 B spill, 3 CTAs/CU!
 *   - Cooperatively dequantizes 16 shared `K` rows (then reuses the same 16 KiB FP32 LDS union
 *     for 16 shared `V` rows) ONCE across 8 queries x 4 heads -> 8x LESS HBM2 KV bandwidth vs 4-head!
 *   - Uniform-wave mask skip, subwave16/32 softmax, and flat 4-cell page-stepped sparse union merge!
 */
__global__ void __launch_bounds__(512)
qsa_attn_flash_grouped_kernel(FlashQsaParams P) {
    constexpr int kBq = 8;
    constexpr int kBh = 4;
    constexpr int kTile = 16;

    union KvTile {
        float k[kTile][kHd];
        float v[kTile][kHd];
    };
    __shared__ __align__(16) KvTile s_kv;
    __shared__ float s_p[kBq][kBh][kTile + 1];
    __shared__ float s_m[kBq][kBh];
    __shared__ float s_l[kBq][kBh];
    __shared__ uint32_t shw_page[kTile];
    __shared__ uint8_t sslot[kTile];
    __shared__ uint8_t s_qmask[kTile];
    __shared__ uint32_t s_qpos[kBq];
    __shared__ int s_cur[kBq];
    __shared__ int s_wid[kBq];
    __shared__ int s_head_cell[kBq];
    __shared__ int s_n_here;
    __shared__ int s_all_dense;
    __shared__ int s_sub_hi;
    __shared__ uint32_t s_max_pos;
    __shared__ uint32_t s_pt_off;

    const int blk_h = static_cast<int>(blockIdx.x); /* 0..5: kvh = blk_h / 3, hg = blk_h % 3 */
    const int kvh = blk_h / 3;
    const int hg = blk_h - kvh * 3;
    const int q_base = static_cast<int>(blockIdx.y) * kBq;
    const int q_max = min(P.n_tokens, q_base + kBq);
    if (q_base >= q_max) return;

    const int tid = static_cast<int>(threadIdx.x); /* 0..511 */
    const int b = tid >> 6;                        /* 0..7 (query in sub-run) */
    const int lane = tid & 63;                     /* 0..63 */

    /* Process contiguous same-sequence & same-dense/sparse sub-runs inside [q_base .. q_max). */
    for (int sub_lo = q_base; sub_lo < q_max; ) {
        if (tid == 0) {
            const uint32_t s = P.seq_of_tok[sub_lo];
            const uint32_t qp0 = P.tok_positions[sub_lo];
            const int run_dense = (qp0 < static_cast<uint32_t>(kIdxTopK) &&
                                   P.widths[sub_lo] == static_cast<int>(qp0 + 1u)) ? 1 : 0;
            int hi = sub_lo + 1;
            while (hi < q_max && P.seq_of_tok[hi] == s) {
                const uint32_t qpi = P.tok_positions[hi];
                const int di = (qpi < static_cast<uint32_t>(kIdxTopK) &&
                                P.widths[hi] == static_cast<int>(qpi + 1u)) ? 1 : 0;
                if (di != run_dense) break;
                ++hi;
            }
            s_sub_hi = hi;
            s_all_dense = run_dense;
            s_pt_off = P.pt_offsets[s];
            uint32_t mp = 0u;
            const int bq_loc = hi - sub_lo;
            for (int j = 0; j < bq_loc; ++j) {
                const uint32_t qp = P.tok_positions[sub_lo + j];
                const int w = P.widths[sub_lo + j];
                s_qpos[j] = qp;
                s_wid[j] = w;
                s_cur[j] = 0;
                if (qp > mp) mp = qp;
                s_head_cell[j] = (w > 0) ? P.cell_ids[static_cast<size_t>(sub_lo + j) * P.cap] : 0x7FFFFFFF;
            }
            s_max_pos = mp;
        }
        __syncthreads();

        const int sub_hi = s_sub_hi;
        const bool is_dense = (s_all_dense != 0);
        if (P.dense_only != 0 && !is_dense) {
            sub_lo = sub_hi;
            continue;
        }
        const int bq = sub_hi - sub_lo;
        const bool active_q = (b < bq);
        const int qi = active_q ? (sub_lo + b) : sub_lo;

        float qv[kBh][4];
        float acc[kBh][4];
        if (active_q) {
            const float* q_row = P.q + (static_cast<size_t>(qi) * kQsaNHead + kvh * kGqa + hg * kBh) * kHd;
#pragma unroll
            for (int h = 0; h < kBh; ++h) {
                const float* qh = q_row + h * kHd;
                qv[h][0] = qh[lane];
                qv[h][1] = qh[lane + 64];
                qv[h][2] = qh[lane + 128];
                qv[h][3] = qh[lane + 192];
                acc[h][0] = 0.0f;
                acc[h][1] = 0.0f;
                acc[h][2] = 0.0f;
                acc[h][3] = 0.0f;
            }
            if (lane < kBh) {
                s_m[b][lane] = -FLT_MAX;
                s_l[b][lane] = 0.0f;
            }
        }
        __syncthreads();

        int dense_c0 = 0;
        const int dense_limit = static_cast<int>(s_max_pos) + 1;

        while (true) {
            if (is_dense) {
                if (dense_c0 >= dense_limit) break;
                const int nh = min(kTile, dense_limit - dense_c0);
                if (tid < nh) {
                    const uint32_t cell = static_cast<uint32_t>(dense_c0 + tid);
                    shw_page[tid] = P.page_table[s_pt_off + (cell >> 2)];
                    sslot[tid] = static_cast<uint8_t>(cell & 3u);
                    uint8_t mask = 0u;
#pragma unroll
                    for (int j = 0; j < kBq; ++j) {
                        if (j < bq && cell <= s_qpos[j]) mask |= static_cast<uint8_t>(1u << j);
                    }
                    s_qmask[tid] = mask;
                }
                if (tid == 0) s_n_here = nh;
                dense_c0 += kTile;
            } else if (tid == 0) {
                const uint32_t* pt = P.page_table + s_pt_off;
                int nh = 0;
                while (nh < kTile) {
                    int min_cell = 0x7FFFFFFF;
                    for (int j = 0; j < bq; ++j) {
                        const int hc = s_head_cell[j];
                        if (hc < min_cell) min_cell = hc;
                    }
                    if (min_cell == 0x7FFFFFFF) break;

                    bool full_page = ((min_cell & 3) == 0) && (nh + 4 <= kTile);
                    uint8_t mask = 0u;
                    for (int j = 0; j < bq; ++j) {
                        const int hc = s_head_cell[j];
                        const bool eq = (hc == min_cell);
                        mask |= eq ? static_cast<uint8_t>(1u << j) : 0u;
                        const bool ok_eq = (s_cur[j] + 3 < s_wid[j]) &&
                            (P.cell_ids[static_cast<size_t>(sub_lo + j) * P.cap + s_cur[j] + 3] == min_cell + 3);
                        full_page = full_page && (eq ? ok_eq : (hc >= min_cell + 4));
                    }

                    const int step = full_page ? 4 : 1;
                    const uint32_t hwp = pt[static_cast<uint32_t>(min_cell) >> 2];
                    for (int j = 0; j < bq; ++j) {
                        if ((mask >> j) & 1u) {
                            const int nc = s_cur[j] + step;
                            s_cur[j] = nc;
                            s_head_cell[j] = (nc < s_wid[j])
                                ? P.cell_ids[static_cast<size_t>(sub_lo + j) * P.cap + nc]
                                : 0x7FFFFFFF;
                        }
                    }
                    for (int sl = 0; sl < step; ++sl) {
                        shw_page[nh + sl] = hwp;
                        sslot[nh + sl] = static_cast<uint8_t>((min_cell & 3) + sl);
                        s_qmask[nh + sl] = mask;
                    }
                    nh += step;
                }
                s_n_here = nh;
            }
            __syncthreads();

            const int n_here = s_n_here;
            if (n_here <= 0) break;

            /* 1. Cooperatively dequantize `n_here` shared K rows into exact FP32 LDS `s_kv.k[16][256]`. */
            for (int idx = tid; idx < n_here * kHd; idx += 512) {
                const int c = idx >> 8;
                const int d = idx & 255;
                const int grp = d >> 6;
                const int off = d & 63;
                const uint32_t hwp = shw_page[c];
                const size_t row_off = static_cast<size_t>(hwp >> 4) * P.block_bytes
                                     + static_cast<size_t>(((hwp & 15u) << 2) + sslot[c]) * P.k_row_bytes;
                const uint8_t* kb = P.k_layer_base + row_off + static_cast<size_t>(kvh * 4 + grp) * kK8GroupBytes;
                const float ksc = f32_from_f16(static_cast<uint16_t>(kb[0] | (static_cast<uint16_t>(kb[1]) << 8)));
                s_kv.k[c][d] = static_cast<float>(reinterpret_cast<const int8_t*>(kb + 2)[off]) * ksc;
            }
            __syncthreads();

            /* 2. Exact IEEE FP32 Q*K scoring with uniform-wave skip + subwave16 online softmax per query `b`. */
            if (active_q) {
                for (int c = 0; c < n_here; ++c) {
                    if (((s_qmask[c] >> b) & 1u) == 0u) {
                        if (lane < kBh) s_p[b][lane][c] = -FLT_MAX;
                        continue;
                    }
                    const float k0 = s_kv.k[c][lane];
                    const float k1 = s_kv.k[c][lane + 64];
                    const float k2 = s_kv.k[c][lane + 128];
                    const float k3 = s_kv.k[c][lane + 192];
#pragma unroll
                    for (int h = 0; h < kBh; ++h) {
                        float dot = fmaf(qv[h][0], k0, fmaf(qv[h][1], k1, fmaf(qv[h][2], k2, qv[h][3] * k3)));
                        dot = wave64_sum(dot);
                        if (lane == 0) {
                            s_p[b][h][c] = dot * P.scale;
                        }
                    }
                }
                wave_fence();
#pragma unroll
                for (int h = 0; h < kBh; ++h) {
                    const float sc = (lane < n_here) ? s_p[b][h][lane] : -FLT_MAX;
                    float cm = sc;
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) cm = fmaxf(cm, __shfl_xor(cm, off, 16));
                    cm = __shfl(cm, 0, 64);
                    const bool valid_cm = (cm > -1e30f);
                    const float old_m = s_m[b][h];
                    const float new_m = valid_cm ? fmaxf(old_m, cm) : old_m;
                    const float corr = (valid_cm && old_m > -1e30f) ? expf(old_m - new_m) : (valid_cm ? 0.0f : 1.0f);
                    acc[h][0] *= corr;
                    acc[h][1] *= corr;
                    acc[h][2] *= corr;
                    acc[h][3] *= corr;
                    const float w = (valid_cm && lane < n_here && sc > -1e30f) ? expf(sc - new_m) : 0.0f;
                    if (lane < n_here) s_p[b][h][lane] = w;
                    float cl = w;
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) cl += __shfl_xor(cl, off, 16);
                    if (lane == 0 && valid_cm) {
                        s_m[b][h] = new_m;
                        s_l[b][h] = fmaf(s_l[b][h], corr, cl);
                    }
                }
                wave_fence();
            }
            __syncthreads();

            /* 3. Cooperatively dequantize `n_here` shared V rows into the SAME FP32 LDS union `s_kv.v[16][256]`. */
            for (int idx = tid; idx < n_here * kHd; idx += 512) {
                const int c = idx >> 8;
                const int d = idx & 255;
                const int vblk = d >> 5;
                const int voff = d & 31;
                const uint32_t hwp = shw_page[c];
                const size_t row_off = static_cast<size_t>(hwp >> 4) * P.block_bytes
                                     + static_cast<size_t>(((hwp & 15u) << 2) + sslot[c]) * P.v_row_bytes;
                const uint8_t* vb = P.v_layer_base + row_off + static_cast<size_t>(kvh * 8 + vblk) * kV4GroupBytes;
                const float vsc = f32_from_f16(static_cast<uint16_t>(vb[0] | (static_cast<uint16_t>(vb[1]) << 8)));
                const uint8_t byte = vb[2 + (voff & 15)];
                const int nib = (voff < 16) ? (byte & 0x0F) : (byte >> 4);
                s_kv.v[c][d] = static_cast<float>(nib - 8) * vsc;
            }
            __syncthreads();

            /* 4. Exact FP32 P*V accumulation across 4 heads x 4 dims per thread. */
            if (active_q) {
                for (int c = 0; c < n_here; ++c) {
                    if (((s_qmask[c] >> b) & 1u) == 0u) continue;
                    const float v0 = s_kv.v[c][lane];
                    const float v1 = s_kv.v[c][lane + 64];
                    const float v2 = s_kv.v[c][lane + 128];
                    const float v3 = s_kv.v[c][lane + 192];
#pragma unroll
                    for (int h = 0; h < kBh; ++h) {
                        const float w = s_p[b][h][c];
                        acc[h][0] = fmaf(w, v0, acc[h][0]);
                        acc[h][1] = fmaf(w, v1, acc[h][1]);
                        acc[h][2] = fmaf(w, v2, acc[h][2]);
                        acc[h][3] = fmaf(w, v3, acc[h][3]);
                    }
                }
            }
            __syncthreads();
        }

        if (active_q) {
            float* out_row = P.out_attn + (static_cast<size_t>(qi) * kQsaNHead + kvh * kGqa + hg * kBh) * kHd;
#pragma unroll
            for (int h = 0; h < kBh; ++h) {
                const float inv_l = (s_l[b][h] > 0.0f) ? (1.0f / s_l[b][h]) : 0.0f;
                out_row[h * kHd + lane]       = acc[h][0] * inv_l;
                out_row[h * kHd + lane + 64]  = acc[h][1] * inv_l;
                out_row[h * kHd + lane + 128] = acc[h][2] * inv_l;
                out_row[h * kHd + lane + 192] = acc[h][3] * inv_l;
            }
        }
        __syncthreads();
        sub_lo = sub_hi;
    }
}

/* Fused QSA 256-pt FWHT + FP64 Sigmoid Gate + Clamped FP16 Output (0 ULP bitwise exact to
 * `launch_fwht256` + `launch_qsa_gate_attn` + `launch_f32_to_f16`, 24 VGPRs, 0 B spill!). */
__global__ void __launch_bounds__(128)
qsa_fwht256_gate_to_f16_kernel(const float* __restrict__ attn_in,
                               const float* __restrict__ gate_logits,
                               uint16_t* __restrict__ out_f16,
                               int64_t n_rows) {
    __shared__ float s[256];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= n_rows) return;
    const int t = static_cast<int>(threadIdx.x);
    const float* r_in = attn_in + row * 256;
    const float* g_in = gate_logits + row * 256;
    s[t] = r_in[t];
    s[t + 128] = r_in[t + 128];
    __syncthreads();

#pragma unroll
    for (int step = 1; step < 256; step <<= 1) {
        const int block = t / step;
        const int idx_in = t % step;
        const int i0 = block * (2 * step) + idx_in;
        const int i1 = i0 + step;
        const float a = s[i0];
        const float b = s[i1];
        __syncthreads();
        s[i0] = vega_fadd_rn(a, b);
        s[i1] = vega_fsub_rn(a, b);
        __syncthreads();
    }

    constexpr float kNorm = 0.0625f;
    uint16_t* dst = out_f16 + row * 256;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int idx = t + half * 128;
        const float fw = vega_fmul_rn(s[idx], kNorm);
        const double g = static_cast<double>(g_in[idx]);
        const float sig = static_cast<float>(1.0 / (1.0 + exp(-g)));
        const float v = vega_fmul_rn(fw, sig);
        dst[idx] = f16_from_f32(isnan(v) ? v : fminf(fmaxf(v, -65504.0f), 65504.0f));
    }
}

} /* anonymous namespace */

VegaStatus launch_fwht256(const float* src, float* dst, int64_t n_rows, hipStream_t stream) noexcept {
    if (n_rows <= 0) return VEGA_OK;
    if (src == nullptr || dst == nullptr) return VEGA_ERR_INVALID_ARG;
    hipLaunchKernelGGL(fwht256_kernel, dim3(static_cast<unsigned>(n_rows)), dim3(128), 0, stream,
                       src, dst, n_rows);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_kv_append_k8v4_paged(void* kv_pool_base, K8V4BlockLayoutDev layout, uint32_t qsa_layer_idx,
                                       const uint32_t* page_table, const uint32_t* token_positions,
                                       const float* k_f32, const float* v_fwht_f32, int n_tokens,
                                       hipStream_t stream) noexcept {
    if (n_tokens <= 0) return VEGA_OK;
    if (kv_pool_base == nullptr || page_table == nullptr || token_positions == nullptr ||
        k_f32 == nullptr || v_fwht_f32 == nullptr || qsa_layer_idx >= layout.qsa_layers) {
        return VEGA_ERR_INVALID_ARG;
    }
    hipLaunchKernelGGL(kv_append_k8v4_paged_kernel,
                       dim3(static_cast<unsigned>(n_tokens)),
                       dim3(512),
                       0,
                       stream,
                       reinterpret_cast<uint8_t*>(kv_pool_base), layout, qsa_layer_idx,
                       page_table, token_positions, k_f32, v_fwht_f32, n_tokens);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_qsa_indexer_append_paged(void* kv_pool_base, K8V4BlockLayoutDev layout, uint32_t qsa_layer_idx,
                                           const uint32_t* page_table, const uint32_t* token_positions,
                                           const float* raw_idx_k, const float* gamma, float eps,
                                           float* slot_tail, float* slot_dead,
                                           const float* rope_cos, const float* rope_sin,
                                           int n_tokens, hipStream_t stream) noexcept {
    if (n_tokens <= 0) return VEGA_OK;
    if (kv_pool_base == nullptr || page_table == nullptr || token_positions == nullptr ||
        raw_idx_k == nullptr || gamma == nullptr || slot_tail == nullptr || slot_dead == nullptr ||
        rope_cos == nullptr || rope_sin == nullptr || qsa_layer_idx >= layout.qsa_layers) {
        return VEGA_ERR_INVALID_ARG;
    }
    hipLaunchKernelGGL(qsa_indexer_append_paged_kernel,
                       dim3(1),
                       dim3(kIdxD),
                       0,
                       stream,
                       reinterpret_cast<uint8_t*>(kv_pool_base), layout, qsa_layer_idx,
                       page_table, token_positions, raw_idx_k, gamma, eps,
                       slot_tail, slot_dead, rope_cos, rope_sin, n_tokens);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_qsa_score_fdot2_paged(const void* kv_pool_base, K8V4BlockLayoutDev layout, uint32_t qsa_layer_idx,
                                        const uint32_t* page_table, const float* q_idx,
                                        const uint32_t* query_positions, int n_queries,
                                        int max_pages, bool strict_causal, float* out_scores,
                                        hipStream_t stream) noexcept {
    if (n_queries <= 0 || max_pages <= 0) return VEGA_OK;
    if (kv_pool_base == nullptr || page_table == nullptr || q_idx == nullptr ||
        query_positions == nullptr || out_scores == nullptr || qsa_layer_idx >= layout.qsa_layers) {
        return VEGA_ERR_INVALID_ARG;
    }
    const dim3 grid(static_cast<unsigned>((max_pages + 3) / 4), static_cast<unsigned>(n_queries));
    hipLaunchKernelGGL(qsa_score_fdot2_paged_kernel, grid, dim3(256), 0, stream,
                       reinterpret_cast<const uint8_t*>(kv_pool_base), layout, qsa_layer_idx,
                       page_table, q_idx, query_positions, n_queries, max_pages,
                       strict_causal ? 1 : 0, out_scores);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_qsa_score_multiseq(const void* kv_pool_base, K8V4BlockLayoutDev layout, uint32_t qsa_layer_idx,
                                     const uint32_t* page_table, const uint32_t* pt_offsets,
                                     const uint32_t* seq_of_tok, const float* q_idx,
                                     const uint32_t* tok_positions, uint32_t num_seqs, int n_tokens,
                                     int max_pages, bool strict_causal, float* out_scores,
                                     hipStream_t stream) noexcept {
    if (n_tokens <= 0 || max_pages <= 0) return VEGA_OK;
    if (kv_pool_base == nullptr || page_table == nullptr || pt_offsets == nullptr ||
        seq_of_tok == nullptr || q_idx == nullptr || tok_positions == nullptr ||
        out_scores == nullptr || qsa_layer_idx >= layout.qsa_layers) {
        return VEGA_ERR_INVALID_ARG;
    }
    const int sc = strict_causal ? 1 : 0;
    const uint8_t* pool = reinterpret_cast<const uint8_t*>(kv_pool_base);
    if (num_seqs == 1u && n_tokens >= 32) {
        const dim3 grid(static_cast<unsigned>((max_pages + 31) / 32),
                        static_cast<unsigned>((n_tokens + 63) / 64));
        hipLaunchKernelGGL(qsa_score_prefill_tiled_kernel,
                           grid,
                           dim3(256),
                           0,
                           stream,
                           pool, layout, qsa_layer_idx, page_table, pt_offsets, seq_of_tok,
                           q_idx, tok_positions, n_tokens, max_pages, sc, out_scores);
    } else if (n_tokens <= 4) {
        const int blocks_p = (max_pages + 3) / 4;
        const unsigned gx = static_cast<unsigned>((blocks_p < 240) ? blocks_p : 240);
        hipLaunchKernelGGL(qsa_score_multiseq_vgpr4_kernel,
                           dim3(gx, 1u),
                           dim3(256),
                           0,
                           stream,
                           pool, layout, qsa_layer_idx, page_table, pt_offsets, seq_of_tok,
                           q_idx, tok_positions, n_tokens, max_pages, sc, out_scores);
    } else {
        const int blocks_p = (max_pages + 3) / 4;
        const unsigned gx = static_cast<unsigned>((blocks_p < 180) ? blocks_p : 180);
        hipLaunchKernelGGL(qsa_score_multiseq_lds8_kernel,
                           dim3(gx, static_cast<unsigned>((n_tokens + 7) / 8)),
                           dim3(256),
                           0,
                           stream,
                           pool, layout, qsa_layer_idx, page_table, pt_offsets, seq_of_tok,
                           q_idx, tok_positions, n_tokens, max_pages, sc, out_scores);
    }
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_qsa_topk_split(const float* scores, const uint32_t* query_positions,
                                 int n_queries, int max_pages, int top_k,
                                 int32_t* out_cell_ids, int32_t* out_widths,
                                 void* /*scratch*/, hipStream_t stream) noexcept {
    if (n_queries <= 0) return VEGA_OK;
    if (scores == nullptr || query_positions == nullptr || out_cell_ids == nullptr ||
        out_widths == nullptr || max_pages <= 0 || top_k <= 0) {
        return VEGA_ERR_INVALID_ARG;
    }
    hipLaunchKernelGGL(qsa_topk_select_emit_kernel,
                       dim3(static_cast<unsigned>(n_queries)),
                       dim3(256),
                       0,
                       stream,
                       scores, query_positions, n_queries, max_pages, top_k,
                       out_cell_ids, out_widths);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_qsa_decode_attn_paged(const float* q, const void* kv_pool_base, K8V4BlockLayoutDev layout,
                                        uint32_t qsa_layer_idx, const uint32_t* page_table,
                                        const int32_t* cell_ids, const int32_t* widths,
                                        int n_queries, int cap, float scale, float* out_attn,
                                        void* scratch, hipStream_t stream) noexcept {
    if (n_queries <= 0) return VEGA_OK;
    if (q == nullptr || kv_pool_base == nullptr || page_table == nullptr || cell_ids == nullptr ||
        widths == nullptr || out_attn == nullptr || scratch == nullptr || cap <= 0 ||
        qsa_layer_idx >= layout.qsa_layers) {
        return VEGA_ERR_INVALID_ARG;
    }
    const int n_chunks = max(1, (cap + kAttnChunk - 1) / kAttnChunk);
    const size_t total_slots = static_cast<size_t>(n_queries) * kKvHeads * n_chunks;
    auto* s_base = reinterpret_cast<float*>(scratch);
    float* part_acc = s_base;
    float* part_m = part_acc + total_slots * (kGqa * kHd);
    float* part_l = part_m + total_slots * kGqa;

    hipLaunchKernelGGL(qsa_decode_chunk_paged_kernel,
                       dim3(static_cast<unsigned>(n_chunks), kKvHeads, static_cast<unsigned>(n_queries)),
                       dim3(256),
                       0,
                       stream,
                       q, reinterpret_cast<const uint8_t*>(kv_pool_base), layout, qsa_layer_idx,
                       page_table, cell_ids, widths, n_chunks, cap, scale,
                       part_acc, part_m, part_l);
    VegaStatus st = status_from_hip(hipGetLastError());
    if (st != VEGA_OK) return st;

    hipLaunchKernelGGL(qsa_decode_merge_kernel,
                       dim3(static_cast<unsigned>(kQsaNHead), static_cast<unsigned>(n_queries)),
                       dim3(kHd),
                       0,
                       stream,
                       part_acc, part_m, part_l, n_chunks, out_attn);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_qsa_prompt_attn_grouped_paged(const float* q, const void* kv_pool_base, K8V4BlockLayoutDev layout,
                                                uint32_t qsa_layer_idx, const uint32_t* page_table,
                                                const int32_t* cell_ids, const int32_t* widths,
                                                int n_queries, int cap, float scale, float* out_attn,
                                                hipStream_t stream) noexcept {
    if (n_queries <= 0) return VEGA_OK;
    if (q == nullptr || kv_pool_base == nullptr || page_table == nullptr || cell_ids == nullptr ||
        widths == nullptr || out_attn == nullptr || cap <= 0 || qsa_layer_idx >= layout.qsa_layers) {
        return VEGA_ERR_INVALID_ARG;
    }
    hipLaunchKernelGGL(qsa_prompt_attn_grouped_paged_kernel,
                       dim3(kKvHeads, static_cast<unsigned>(n_queries)),
                       dim3(256),
                       0,
                       stream,
                       q, reinterpret_cast<const uint8_t*>(kv_pool_base), layout, qsa_layer_idx,
                       page_table, cell_ids, widths, cap, scale, out_attn);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_qsa_flash_grouped_multiseq(const float* q, const void* kv_pool_base, K8V4BlockLayoutDev layout,
                                             uint32_t qsa_layer_idx, const uint32_t* page_table,
                                             const uint32_t* pt_offsets, const uint32_t* seq_of_tok,
                                             const uint32_t* tok_positions, const int32_t* cell_ids,
                                             const int32_t* widths, int n_tokens, int cap, float scale,
                                             float* out_attn, hipStream_t stream,
                                             bool dense_only) noexcept {
    if (n_tokens <= 0) return VEGA_OK;
    if (q == nullptr || kv_pool_base == nullptr || page_table == nullptr || pt_offsets == nullptr ||
        seq_of_tok == nullptr || tok_positions == nullptr || cell_ids == nullptr || widths == nullptr ||
        out_attn == nullptr || cap <= 0 || qsa_layer_idx >= layout.qsa_layers) {
        return VEGA_ERR_INVALID_ARG;
    }
    const uint8_t* pool_bytes = reinterpret_cast<const uint8_t*>(kv_pool_base);
    const uint8_t* k_layer_base = pool_bytes + static_cast<size_t>(qsa_layer_idx) * layout.per_layer_bytes();
    const uint8_t* v_layer_base = k_layer_base + layout.layer_k_bytes();
    const uint32_t block_bytes = static_cast<uint32_t>(layout.total_block_bytes());
    FlashQsaParams fp{
        q, k_layer_base, v_layer_base, page_table, pt_offsets, seq_of_tok, tok_positions,
        cell_ids, widths, out_attn, block_bytes, layout.k_row_bytes, layout.v_row_bytes,
        n_tokens, cap, scale, dense_only ? 1 : 0
    };
    const dim3 grid(6u, static_cast<unsigned>((n_tokens + 7) / 8));
    hipLaunchKernelGGL(qsa_attn_flash_grouped_kernel,
                       grid,
                       dim3(512),
                       0,
                       stream,
                       fp);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_qsa_gate_attn(const float* attn_in, const float* gate_logits, float* out,
                                int64_t n_elems, hipStream_t stream) noexcept {
    if (n_elems <= 0) return VEGA_OK;
    if (attn_in == nullptr || gate_logits == nullptr || out == nullptr) return VEGA_ERR_INVALID_ARG;
    hipLaunchKernelGGL(qsa_gate_attn_kernel,
                       dim3(static_cast<unsigned>((n_elems + 255) / 256)),
                       dim3(256),
                       0,
                       stream,
                       attn_in, gate_logits, out, n_elems);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_qsa_gate_quantize_q8_1(const float* attn_in, const float* gate_logits,
                                         block_q8_1* out_q8, int64_t n_elems, hipStream_t stream) noexcept {
    if (n_elems <= 0) return VEGA_OK;
    if (attn_in == nullptr || gate_logits == nullptr || out_q8 == nullptr || (n_elems & 31) != 0) {
        return VEGA_ERR_INVALID_ARG;
    }
    hipLaunchKernelGGL(qsa_gate_quantize_q8_1_kernel,
                       dim3(static_cast<unsigned>((n_elems + 255) / 256)),
                       dim3(256),
                       0,
                       stream,
                       attn_in, gate_logits, out_q8, n_elems);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_qsa_fwht256_gate_quantize_q8_1(const float* attn_in, const float* gate_logits,
                                                 block_q8_1* out_q8, int64_t n_rows, hipStream_t stream) noexcept {
    if (n_rows <= 0) return VEGA_OK;
    if (attn_in == nullptr || gate_logits == nullptr || out_q8 == nullptr) {
        return VEGA_ERR_INVALID_ARG;
    }
    hipLaunchKernelGGL(qsa_fwht256_gate_quantize_q8_1_kernel,
                       dim3(static_cast<unsigned>(n_rows)),
                       dim3(128),
                       0,
                       stream,
                       attn_in, gate_logits, out_q8, n_rows);
    return status_from_hip(hipGetLastError());
}

VegaStatus launch_qsa_fwht256_gate_to_f16(const float* attn_in, const float* gate_logits,
                                          uint16_t* out_f16, int64_t n_rows, hipStream_t stream) noexcept {
    if (n_rows <= 0) return VEGA_OK;
    if (attn_in == nullptr || gate_logits == nullptr || out_f16 == nullptr) {
        return VEGA_ERR_INVALID_ARG;
    }
    hipLaunchKernelGGL(qsa_fwht256_gate_to_f16_kernel,
                       dim3(static_cast<unsigned>(n_rows)),
                       dim3(128),
                       0,
                       stream,
                       attn_in, gate_logits, out_f16, n_rows);
    return status_from_hip(hipGetLastError());
}

} /* namespace vegart::kernels */
