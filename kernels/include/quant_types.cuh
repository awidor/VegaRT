/*
 * VegaRT Standalone Quantization Block Layouts, Model Geometry Constants, and
 * Unified Paged k8v4 + Paged FP32 idx_pooled CoW Block Offset Helpers.
 *
 * Byte-for-byte consistent with `crates/vegart-core/src/quant.rs` and `geometry.rs`.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_fp16.h>

namespace vegart {

/* --- Validated Qwen3.8-Flash-Next Default Geometry Constants --- */
constexpr int kNEmbd = 2560;
constexpr int kNLayers = 48;
constexpr int kQsaInterval = 4;
constexpr int kNVocab = 248320;
constexpr int kHc = 4;
constexpr int kHcDim = kHc * kNEmbd;      /* 10,240 */
constexpr int kHcLr = 320;
constexpr int kNExperts = 512;
constexpr int kTopKExperts = 10;
constexpr int kNFf = 640;

/* GDN geometry */
constexpr int kGdnS = 128;
constexpr int kGdnHK = 16;
constexpr int kGdnHV = 48;
constexpr int kGdnDConv = 4;
constexpr int kGdnConvChannels = 2 * kGdnS * kGdnHK + kGdnS * kGdnHV; /* 10,240 */
constexpr int kGdnValueDim = kGdnS * kGdnHV;                          /* 6,144 */
constexpr size_t kGdnStateFloatsPerLayer = static_cast<size_t>(kGdnS) * kGdnHV * kGdnS; /* 786,432 (3.0 MiB) */
constexpr size_t kGdnConvFloatsPerLayer = static_cast<size_t>(kGdnDConv - 1) * kGdnConvChannels; /* 30,720 (120 KiB) */
constexpr size_t kGdnBytesPerLayer = (kGdnStateFloatsPerLayer + kGdnConvFloatsPerLayer) * sizeof(float); /* 3,268,608 B */

/* QSA + Paged CoW Block Geometry (single compile-time layout: k8v4 + paged FP32 idx_pooled) */
constexpr int kQsaNHead = 24;
constexpr int kQsaNHeadKv = 2;
constexpr int kQsaGqa = kQsaNHead / kQsaNHeadKv; /* 12 */
constexpr int kQsaHeadDim = 256;
constexpr int kQsaNRot = 64;
constexpr int kIdxQHeads = 4;
constexpr int kIdxDim = 128;
constexpr int kIdxTopK = 2048;

constexpr int kTokensPerPage = 4;        /* Hardware PageId granularity == idx_block */
constexpr int kIdxTopKCap = kIdxTopK + kTokensPerPage - 1; /* 2051: 2048 + up to 3 tail cells */
constexpr int kPagesPerBlock = 16;       /* 64 tokens per CoW BlockId */
constexpr int kTokensPerBlock = 64;      /* kTokensPerPage * kPagesPerBlock */

/* Per-Layer Embedding (PLE, Layer 1) geometry */
constexpr int kPleNHeads = 16;
constexpr int kPleHeadDim = 160;
constexpr int kPleRowBytes = 90;         /* 5 IQ4_NL blocks * 18 B */
constexpr int kPleConvKernel = 4;
constexpr int kPleDil = 3;
constexpr int kPleHist = (kPleConvKernel - 1) * kPleDil; /* 9 */
constexpr size_t kPleHistBytes = static_cast<size_t>(kHcDim) * kPleHist * sizeof(float); /* 368,640 B */

constexpr int kK8GroupSize = 64;
constexpr int kK8GroupBytes = 66;        /* 2 B FP16 scale + 64 B int8 quants */
constexpr int kV4GroupSize = 32;
constexpr int kV4GroupBytes = 18;        /* block_q4_0: 2 B FP16 scale + 16 B nibbles */

constexpr int kKvElemsPerTok = kQsaNHeadKv * kQsaHeadDim; /* 512 */
constexpr int kK8RowBytes = (kKvElemsPerTok / kK8GroupSize) * kK8GroupBytes; /* 528 */
constexpr int kV4RowBytes = (kKvElemsPerTok / kV4GroupSize) * kV4GroupBytes; /* 288 */
constexpr int kIdxPageBytes = kIdxDim * static_cast<int>(sizeof(float));     /* 512 */

/* --- Exact GGML Quantization Block Structs --- */
constexpr int kQK2_0 = 64;
constexpr int kQK4_0 = 32;
constexpr int kQK4_NL = 32;
constexpr int kQK5_0 = 32;
constexpr int kQK5_1 = 32;
constexpr int kQK8_0 = 32;
constexpr int kQK8_1 = 32;
constexpr int kQK_K = 256;
constexpr int kKScaleSize = 12;

struct block_q2_0 {
    __half d;
    uint8_t qs[kQK2_0 / 4];
};
static_assert(sizeof(block_q2_0) == 18, "block_q2_0 must be 18 B");

struct block_q4_0 {
    __half d;
    uint8_t qs[kQK4_0 / 2];
};
static_assert(sizeof(block_q4_0) == 18, "block_q4_0 must be 18 B");

struct block_q5_0 {
    __half d;
    uint8_t qh[4];
    uint8_t qs[kQK5_0 / 2];
};
static_assert(sizeof(block_q5_0) == 22, "block_q5_0 must be 22 B");

struct block_q5_1 {
    __half2 dm;
    uint8_t qh[4];
    uint8_t qs[kQK5_1 / 2];
};
static_assert(sizeof(block_q5_1) == 24, "block_q5_1 must be 24 B");

struct block_q8_0 {
    __half d;
    int8_t qs[kQK8_0];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be 34 B");

struct block_q8_1 {
    __half2 ds;
    int8_t qs[kQK8_1];
};
static_assert(sizeof(block_q8_1) == 36, "block_q8_1 must be 36 B");

struct block_q4_K {
    __half2 dm;
    uint8_t scales[kKScaleSize];
    uint8_t qs[kQK_K / 2];
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be 144 B");

struct block_q5_K {
    __half2 dm;
    uint8_t scales[kKScaleSize];
    uint8_t qh[kQK_K / 8];
    uint8_t qs[kQK_K / 2];
};
static_assert(sizeof(block_q5_K) == 176, "block_q5_K must be 176 B");

struct block_q6_K {
    uint8_t ql[kQK_K / 2];
    uint8_t qh[kQK_K / 4];
    int8_t scales[kQK_K / 16];
    __half d;
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K must be 210 B");

struct block_q8_K {
    float d;
    int8_t qs[kQK_K];
    int16_t bsums[kQK_K / 16];
};
static_assert(sizeof(block_q8_K) == 292, "block_q8_K must be 292 B");

struct block_iq2_xxs {
    __half d;
    uint16_t qs[kQK_K / 8];
};
static_assert(sizeof(block_iq2_xxs) == 66, "block_iq2_xxs must be 66 B");

struct block_iq2_xs {
    __half d;
    uint16_t qs[kQK_K / 8];
    uint8_t scales[kQK_K / 32];
};
static_assert(sizeof(block_iq2_xs) == 74, "block_iq2_xs must be 74 B");

struct block_iq2_s {
    __half d;
    uint8_t qs[kQK_K / 4];
    uint8_t qh[kQK_K / 32];
    uint8_t scales[kQK_K / 32];
};
static_assert(sizeof(block_iq2_s) == 82, "block_iq2_s must be 82 B");

struct block_iq3_xxs {
    __half d;
    uint8_t qs[3 * kQK_K / 8];
};
static_assert(sizeof(block_iq3_xxs) == 98, "block_iq3_xxs must be 98 B");

struct block_iq3_s {
    __half d;
    uint8_t qs[kQK_K / 4];
    uint8_t qh[kQK_K / 32];
    uint8_t signs[kQK_K / 8];
    uint8_t scales[kQK_K / 64];
};
static_assert(sizeof(block_iq3_s) == 110, "block_iq3_s must be 110 B");

struct block_iq4_nl {
    __half d;
    uint8_t qs[kQK4_NL / 2];
};
static_assert(sizeof(block_iq4_nl) == 18, "block_iq4_nl must be 18 B");

struct block_iq4_xs {
    __half d;
    uint16_t scales_h;
    uint8_t scales_l[kQK_K / 64];
    uint8_t qs[kQK_K / 2];
};
static_assert(sizeof(block_iq4_xs) == 136, "block_iq4_xs must be 136 B");

/*
 * Exact CoW PagedKvPool block layout helper matching `crates/vegart-core/src/quant.rs::K8V4BlockLayout`.
 *
 * Inside each 64-token physical BlockId (contiguous for single-DMA L1<->L2<->L3 block spill):
 *   for each QSA layer l in 0..qsa_layers:
 *     K[64 tokens][k_row_bytes]               (64 * 528 = 33,792 B)
 *     V[64 tokens][v_row_bytes]               (64 * 288 = 18,432 B)
 *     idx_pooled[16 pages][idx_page_bytes]    (16 * 512 =  8,192 B)
 *   per_layer_bytes = 60,416 B
 *   total_block_bytes (6 QSA layers) = 362,496 B
 */
struct K8V4BlockLayoutDev {
    uint32_t qsa_layers;
    uint32_t k_row_bytes;
    uint32_t v_row_bytes;
    uint32_t idx_page_bytes;

    __host__ __device__ __forceinline__ size_t layer_k_bytes() const noexcept {
        return static_cast<size_t>(kTokensPerBlock) * k_row_bytes;
    }
    __host__ __device__ __forceinline__ size_t layer_v_bytes() const noexcept {
        return static_cast<size_t>(kTokensPerBlock) * v_row_bytes;
    }
    __host__ __device__ __forceinline__ size_t layer_idx_bytes() const noexcept {
        return static_cast<size_t>(kPagesPerBlock) * idx_page_bytes;
    }
    __host__ __device__ __forceinline__ size_t per_layer_bytes() const noexcept {
        return layer_k_bytes() + layer_v_bytes() + layer_idx_bytes();
    }
    __host__ __device__ __forceinline__ size_t total_block_bytes() const noexcept {
        return static_cast<size_t>(qsa_layers) * per_layer_bytes();
    }

    __host__ __device__ __forceinline__ size_t k_row_offset(uint32_t block_id, uint32_t layer_idx,
                                                            uint32_t tok_in_block) const noexcept {
        return static_cast<size_t>(block_id) * total_block_bytes()
             + static_cast<size_t>(layer_idx) * per_layer_bytes()
             + static_cast<size_t>(tok_in_block) * k_row_bytes;
    }

    __host__ __device__ __forceinline__ size_t v_row_offset(uint32_t block_id, uint32_t layer_idx,
                                                            uint32_t tok_in_block) const noexcept {
        return static_cast<size_t>(block_id) * total_block_bytes()
             + static_cast<size_t>(layer_idx) * per_layer_bytes()
             + layer_k_bytes()
             + static_cast<size_t>(tok_in_block) * v_row_bytes;
    }

    __host__ __device__ __forceinline__ size_t idx_page_offset(uint32_t block_id, uint32_t layer_idx,
                                                               uint32_t page_in_block) const noexcept {
        return static_cast<size_t>(block_id) * total_block_bytes()
             + static_cast<size_t>(layer_idx) * per_layer_bytes()
             + layer_k_bytes()
             + layer_v_bytes()
             + static_cast<size_t>(page_in_block) * idx_page_bytes;
    }

    /* Decode hardware PageId (`block_id * 16 + page_in_block`) + slot_in_page (`0..3`) directly to byte offsets. */
    __host__ __device__ __forceinline__ size_t k_row_offset_page(uint32_t hw_page, uint32_t layer_idx,
                                                                 uint32_t slot_in_page) const noexcept {
        const uint32_t blk = hw_page >> 4;
        const uint32_t pib = hw_page & 15u;
        return k_row_offset(blk, layer_idx, pib * kTokensPerPage + slot_in_page);
    }

    __host__ __device__ __forceinline__ size_t v_row_offset_page(uint32_t hw_page, uint32_t layer_idx,
                                                                 uint32_t slot_in_page) const noexcept {
        const uint32_t blk = hw_page >> 4;
        const uint32_t pib = hw_page & 15u;
        return v_row_offset(blk, layer_idx, pib * kTokensPerPage + slot_in_page);
    }

    __host__ __device__ __forceinline__ size_t idx_page_offset_page(uint32_t hw_page,
                                                                    uint32_t layer_idx) const noexcept {
        const uint32_t blk = hw_page >> 4;
        const uint32_t pib = hw_page & 15u;
        return idx_page_offset(blk, layer_idx, pib);
    }
};

} /* namespace vegart */
