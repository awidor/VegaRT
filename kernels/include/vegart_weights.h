/*
 * VegaRT Pure C POD Weight, KV Pool & Slot State Arena Descriptors for gfx906 HIP Stages.
 *
 * Passed as the opaque `stage0_weights`, `stage1_weights`, and `dflash2_weights` pointers in
 * `kernels/include/vegart_ffi.h`. Plain POD structs only — zero C++ STL or exceptions.
 */
#ifndef VEGART_WEIGHTS_H
#define VEGART_WEIGHTS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VEGART_WEIGHTS_ABI_VERSION 2u

/* GGML quant type codes used across VegaRT GGUF loader and gfx906 kernels. */
enum {
    VEGA_QUANT_F32 = 0,
    VEGA_QUANT_F16 = 1,
    VEGA_QUANT_Q4_0 = 2,
    VEGA_QUANT_Q4_1 = 3,
    VEGA_QUANT_Q5_0 = 6,
    VEGA_QUANT_Q5_1 = 7,
    VEGA_QUANT_Q8_0 = 8,
    VEGA_QUANT_Q8_1 = 9,
    VEGA_QUANT_Q2_K = 10,
    VEGA_QUANT_Q3_K = 11,
    VEGA_QUANT_Q4_K = 12,
    VEGA_QUANT_Q5_K = 13,
    VEGA_QUANT_Q6_K = 14,
    VEGA_QUANT_Q8_K = 15,
    VEGA_QUANT_IQ2_XXS = 16,
    VEGA_QUANT_IQ2_XS = 17,
    VEGA_QUANT_IQ3_XXS = 18,
    VEGA_QUANT_IQ1_S = 19,
    VEGA_QUANT_IQ4_NL = 20,
    VEGA_QUANT_IQ3_S = 21,
    VEGA_QUANT_IQ2_S = 22,
    VEGA_QUANT_IQ4_XS = 23,
    VEGA_QUANT_IQ1_M = 29,
    VEGA_QUANT_BF16 = 30,
    VEGA_QUANT_Q2_0 = 42
};

/* Planar Q6_K matrix view (load-time repacked for coalesced wave64 LM-head / indexed head). */
typedef struct VegaPlanarQ6KView {
    const int32_t* ql;
    const int32_t* qh;
    const int8_t* scales;
    const uint16_t* d;
    uint32_t n_in;
    uint32_t n_out;
} VegaPlanarQ6KView;

/* Structure-of-Arrays (SoA) Q8_0 matrix view (load-time repacked for coalesced wave64 MMVQ). */
typedef struct VegaSoaQ80View {
    const int8_t* qs;
    const uint16_t* d;
    uint32_t n_in;
    uint32_t n_out;
} VegaSoaQ80View;

/* Resident 100%-HBM2 expert blob layout for one layer (zero CPU misses / zero doorbells). */
typedef struct VegaLayerMoeWeights {
    uint32_t gu_quant_type;     /* e.g. IQ3_S (21), IQ3_XXS (18), IQ2_S (22), IQ4_XS (23), Q5_K (13) */
    uint32_t down_quant_type;   /* e.g. IQ4_NL (20), Q2_0 (42), Q5_K (13), Q8_0 (8) */
    uint32_t n_experts;         /* 512 */
    uint32_t top_k;             /* 10 */
    uint32_t n_ff;              /* 640 */
    uint32_t gu_row_bytes;
    uint32_t down_row_bytes;
    uint32_t reserved;
    uint64_t up_offset;         /* byte offset of up weights inside each expert blob */
    uint64_t down_offset;       /* byte offset of down weights inside each expert blob */
    const uint64_t* expert_ptrs;/* device array [n_experts] of GPU device pointers (100% resident!) */
    const uint16_t* router_bf16;/* [n_experts, n_embd] BF16 router weights */
    const uint16_t* shexp_gate_bf16; /* [1, n_embd] shared expert scalar gate */
    const void* shexp_gate_w;
    const void* shexp_up_w;
    const void* shexp_down_w;
    uint32_t shexp_gate_quant_type;
    uint32_t shexp_up_quant_type;
    uint32_t shexp_down_quant_type;
    uint32_t reserved2;
    VegaSoaQ80View shexp_down_soa;
    VegaPlanarQ6KView shexp_gate_q6k;
    VegaPlanarQ6KView shexp_up_q6k;
} VegaLayerMoeWeights;

/* Hyper-connection (gated residual, hc=4, hc_lr=320) weights for one sub-block (attn or moe). */
typedef struct VegaHcWeights {
    const float* w_norm;        /* [hc * n_embd] FP32 */
    const uint16_t* w_down;     /* [hc_lr, hc * n_embd] BF16 or pre-converted FP16 */
    const uint16_t* w_up;       /* [hc * n_embd, hc_lr] BF16 or pre-converted FP16 */
    const uint16_t* w_inject;   /* [hc, hc * n_embd] BF16 or pre-converted FP16 (optional) */
    uint32_t weights_are_f16;   /* 0 = BF16 (default), 1 = load-time saturating FP16 */
    uint32_t reserved;
} VegaHcWeights;

/* Complete device weight descriptor for one trunk layer (either GDN or QSA). */
typedef struct VegaLayerWeights {
    uint32_t layer_idx;
    uint32_t is_qsa;            /* 0 = GDN, 1 = QSA */
    uint32_t qsa_local_idx;     /* 0..5 within stage if is_qsa == 1 */
    uint32_t gdn_local_idx;     /* 0..18 (stage 0) or 0..16 (stage 1) if is_qsa == 0 */
    uint32_t is_dflash2_tap;    /* 1 if this layer captures a DFlash2 tap */
    uint32_t tap_local_idx;     /* 0..1 (stage 0) or 0..2 (stage 1) */

    VegaHcWeights attn_hc;
    VegaHcWeights moe_hc;

    /* GDN weights (valid when is_qsa == 0) */
    const void* gdn_qkv_w;      /* Q6_K */
    const void* gdn_gate_w;     /* Q4_K */
    const void* gdn_out_w;      /* Q8_0 (or SoA Q8_0 via gdn_out_soa) */
    VegaSoaQ80View gdn_out_soa;
    VegaPlanarQ6KView gdn_qkv_q6k;
    VegaPlanarQ6KView gdn_gate_q6k;
    const uint16_t* gdn_alpha_bf16;
    const uint16_t* gdn_beta_bf16;
    const float* gdn_dt_bias;
    const float* gdn_ssm_a;
    const float* gdn_conv1d_w;
    const float* gdn_ssm_norm;
    uint32_t gdn_qkv_quant;
    uint32_t gdn_gate_quant;

    /* QSA weights (valid when is_qsa == 1) */
    const void* qsa_q_w;        /* Q4_K / Q5_K / Q6_K / IQ4_XS */
    const void* qsa_k_w;        /* Q6_K / IQ4_XS */
    const void* qsa_v_w;        /* Q6_K / Q5_K */
    const void* qsa_out_w;      /* Q8_0 */
    VegaSoaQ80View qsa_out_soa;
    VegaPlanarQ6KView qsa_q_q6k;
    const uint16_t* qsa_idx_q_bf16; /* [512, 2560] BF16 */
    const uint16_t* qsa_idx_k_bf16; /* [128, 2560] BF16 */
    const float* qsa_q_norm;
    const float* qsa_k_norm;
    const float* qsa_idx_q_norm;    /* [128] FP32 */
    const float* qsa_idx_k_norm;    /* [128] FP32 */
    uint32_t qsa_q_quant;
    uint32_t qsa_k_quant;
    uint32_t qsa_v_quant;
    uint32_t qsa_reserved;

    /* PLE block weights (optional on layers that carry PLE) */
    const void* ple_key_w;
    const uint16_t* ple_val_bf16;
    const float* ple_norm_key;
    const float* ple_norm_query;
    const float* ple_norm_conv;
    const uint16_t* ple_conv1d_f16;
    uint32_t ple_key_quant;
    uint32_t has_ple;

    VegaLayerMoeWeights moe;
} VegaLayerWeights;

/* Unified 64-token CoW PagedKvPool descriptor for one stage (`k8v4` + paged FP32 `idx_pooled`). */
typedef struct VegaKvPoolDesc {
    void* pool_base;            /* Device pointer to contiguous [num_blocks * block_bytes] slab */
    uint32_t num_blocks;
    uint32_t qsa_layers;        /* 6 per stage on Qwen3.8-Flash-Next */
    uint32_t k_row_bytes;       /* 528 */
    uint32_t v_row_bytes;       /* 288 */
    uint32_t idx_page_bytes;    /* 512 (128 * sizeof(float)) */
    uint32_t block_bytes;       /* 362,496 for 6 QSA layers */
} VegaKvPoolDesc;

/* Stage-wide execution context (weights + pools + pre-allocated scratch workspace; zero runtime malloc!). */
typedef struct VegaStageContext {
    uint32_t abi_version;       /* Must equal VEGART_WEIGHTS_ABI_VERSION */
    uint32_t struct_size;       /* Must equal sizeof(VegaStageContext) */
    uint32_t stage_id;          /* 0 or 1 */
    uint32_t n_layers;          /* 25 on stage 0, 23 on stage 1 */
    uint32_t n_embd;            /* 2560 */
    uint32_t vocab_size;        /* 248320 */
    uint32_t max_slots;         /* 8..16 */
    uint32_t max_batch_tokens;  /* 2048 */
    float rms_eps;              /* 1e-6 */
    uint32_t reserved;

    const VegaLayerWeights* layers; /* [n_layers] host/managed array of layer descriptors */
    VegaKvPoolDesc kv_pool;

    /* Per-slot persistent recurrent state base pointers on this stage */
    void* gdn_slot_states;      /* [max_slots * stage_gdn_bytes] */
    void* ple_slot_hist;        /* [max_slots * ple_hist_bytes] */
    void* qsa_idx_tails;        /* [max_slots * qsa_layers * 3 * 128 * sizeof(float)] */
    void* qsa_idx_dead;         /* [max_slots * qsa_layers * 128 * sizeof(float)] */
    void* tap_slot_rings;       /* [max_slots * stage_tap_bytes] */

    /* Stage 0 token embedding (NULL on Stage 1) */
    const void* tok_emb_w;
    uint32_t tok_emb_quant;
    uint32_t tok_emb_row_bytes;

    /* Stage 1 output hyper-connection (`output_hc_*`) & planar Q6_K LM head (NULL on Stage 0) */
    VegaHcWeights output_hc;
    VegaPlanarQ6KView lm_head_q6k;

    /* Pre-built device FP32 RoPE tables [max_pos, n_rot/2] */
    const float* rope_cos_tab;
    const float* rope_sin_tab;
    uint32_t rope_max_pos;
    uint32_t rope_n_rot;

    /* Pre-allocated stage scratch arena (zero token-path cudaMalloc/hipMalloc!) */
    void* scratch_base;
    uint64_t scratch_bytes;

    /* Optional rocBLAS handle (opaque rocblas_handle created at init, NULL if unused) */
    void* rocblas_handle;

    /* Pre-allocated device ReplaySSM buffers for exact sub-ms speculative rollback (NULL if unused). */
    void* replay_gdn_qkv;       /* [stage_gdn_layers, replay_max_tokens, 10240] FP32 */
    void* replay_gdn_gate;      /* [stage_gdn_layers, replay_max_tokens, 48] FP32 */
    void* replay_gdn_beta;      /* [stage_gdn_layers, replay_max_tokens, 48] FP32 */
    void* replay_ple_norm;      /* [replay_max_tokens, 10240] FP32 (Stage 0 only, NULL on Stage 1) */
    void* replay_qsa_idx_k;     /* [qsa_layers, replay_max_tokens, 128] FP32 */
    uint32_t replay_max_tokens; /* 0 disables replay capture */
    uint32_t replay_reserved;   /* Must be 0 */
} VegaStageContext;

/* Split Q4_0 matrix view (nibble plane + FP16 block scale plane) for wave64 DFlash2 GEMM. */
typedef struct VegaQ4TiledMat {
    const int8_t* wq;   /* [n_out, n_in / 2] raw Q4_0 nibble bytes (16 B per 32-elem block) */
    const uint16_t* wd; /* [n_out, n_in / 32] uint16 FP16 block scales */
} VegaQ4TiledMat;

/* Per-layer weight descriptor for the 5-layer Q4_0 DFlash2 block-diffusion drafter. */
typedef struct VegaDFlash2LayerWeights {
    const float* input_norm;      /* [2560] */
    const float* post_attn_norm;  /* [2560] */
    const float* attn_conv_base;  /* [4 * 2560] */
    const float* mlp_conv_base;   /* [4 * 2560] */
    const float* q_norm;          /* [128] */
    const float* k_norm;          /* [128] */
    VegaQ4TiledMat attn_conv_kp;  /* 640 x 2560 */
    VegaQ4TiledMat mlp_conv_kp;   /* 640 x 2560 */
    VegaQ4TiledMat q_proj;        /* 4096 x 2560 */
    VegaQ4TiledMat k_proj;        /* 1024 x 2560 */
    VegaQ4TiledMat v_proj;        /* 1024 x 2560 */
    VegaQ4TiledMat o_proj;        /* 2560 x 4096 */
    VegaQ4TiledMat gate_proj;     /* 7680 x 2560 */
    VegaQ4TiledMat up_proj;       /* 7680 x 2560 */
    VegaQ4TiledMat down_proj;     /* 2560 x 7680 */
} VegaDFlash2LayerWeights;

/* Stage 1 DFlash2 5-layer Q4_0 drafter weights & workspace descriptor (DF2P v1). */
typedef struct VegaDFlash2Context {
    uint32_t abi_version;        /* Must equal VEGART_WEIGHTS_ABI_VERSION */
    uint32_t struct_size;        /* Must equal sizeof(VegaDFlash2Context) */
    uint32_t n_layers;           /* 5 */
    uint32_t n_embd;             /* 2560 */
    uint32_t n_heads;            /* 32 */
    uint32_t n_kv_heads;         /* 8 */
    uint32_t head_dim;           /* 128 */
    uint32_t inter_size;         /* 7680 */
    uint32_t window;             /* 2048 */
    uint32_t conv_group;         /* 16 */
    uint32_t mask_token;         /* 248077 */
    uint32_t selector_rank;      /* 256 */
    uint32_t vocab_size;         /* 248320 */
    uint32_t indexed_vocab_size; /* e.g. 106299 (0 = full target vocab) */
    uint32_t max_slots;          /* 8..16 */
    uint32_t ring_slots;         /* 2064 */
    float rms_eps;               /* 1e-6 */
    float rope_theta;            /* 10000.0 */

    const void* tok_emb_w;
    uint32_t tok_emb_quant;
    uint32_t tok_emb_row_bytes;
    VegaPlanarQ6KView target_head_q6k;
    const int32_t* indexed_vocab_ids; /* [indexed_vocab_size] mapping to full vocab IDs */

    /* DF2P v1 weights + candidate selector */
    VegaQ4TiledMat fc_weight;              /* 2560 x 12800 */
    const float* hidden_norm;              /* [2560] */
    const float* final_norm;               /* [2560] */
    const VegaDFlash2LayerWeights* layers; /* [n_layers] host array */
    VegaQ4TiledMat selector_proj;          /* 256 x 2560 */
    const uint8_t* pred_codebook_q4;       /* [vocab_size * 144] raw GGML Q4_0 */
    const uint8_t* succ_codebook_q4;       /* [vocab_size * 144] raw GGML Q4_0 */

    /* Per-slot persistent KV rings & epoch-tagged position tables on Stage 1 */
    void* kv_rings_base;    /* [max_slots, n_layers, 2 (K,V), n_kv_heads, ring_slots, head_dim] FP16 */
    int64_t* ring_tags;     /* [max_slots, ring_slots] ((epoch << 32) | pos, -1 = invalid) */
    int32_t* slot_epochs;   /* [max_slots] monotonic per-slot ring invalidation epoch */

    void* scratch_base;
    uint64_t scratch_bytes;
} VegaDFlash2Context;

#ifdef __cplusplus
}
#endif

#endif /* VEGART_WEIGHTS_H */
