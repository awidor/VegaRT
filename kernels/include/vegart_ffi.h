/*
 * VegaRT Pure C ABI Contract for gfx906 HIP Kernels (libvegart_kernels.a).
 *
 * Rules (AGENTS.md):
 *   - Thin extern "C" boundary: plain POD structs and pointers only.
 *   - Every function returns an explicit int32_t status code (never throws C++ exceptions).
 *   - Fixed 2-stage pipeline (PP=2) over pinned host-RAM bounce.
 *   - Single compile-time KV layout: k8v4 + paged FP32 idx_pooled (page_size=4, 64-tok blocks).
 *
 * Buffer Lifetime & Stage Ownership Contract:
 *   - Caller owns all host/device input & output slabs referenced by descriptor pointers until
 *     either the launch stream synchronizes (`vegart_stream_sync`) or `vegart_stage_quiesce`
 *     completes on the owning device ordinal.
 *   - On any non-VEGA_OK return from stage execution or graph launch, the caller MUST invoke
 *     `vegart_stage_quiesce` on Stage 0 and Stage 1 before recycling slots or L1 KV block pins.
 *
 * Causal `idx_pooled` Contract (Mandatory for Output Parity):
 *   - Every query token at logical position `pos` MUST compute sparse QSA page selection over
 *     tokens `<= pos` only. Masking future K/V rows alone is insufficient: within a 4-token
 *     page (`page_size = 4`), later tokens written in the same prefill chunk or speculative
 *     verify window MUST NOT influence `idx_pooled` seen by earlier queries in that chunk/window.
 */
#ifndef VEGART_FFI_H
#define VEGART_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VEGART_FFI_ABI_VERSION 5u

typedef int32_t VegaStatus;

enum {
    VEGA_OK = 0,
    VEGA_ERR_INVALID_ARG = 1,
    VEGA_ERR_HIP_RUNTIME = 2,
    VEGA_ERR_OUT_OF_MEMORY = 3,
    VEGA_ERR_UNSUPPORTED = 4,
    VEGA_ERR_GRAPH_CAPTURE = 5,
    VEGA_ERR_NAN_DETECTED = 6,
    VEGA_ERR_NOT_READY = 7,
    VEGA_ERR_ABI_MISMATCH = 8
};

/* Optional bitflags for VegaStageStepParams.flags. */
enum {
    VEGA_STEP_FLAG_NONE = 0u,
    /* Enforce fixed-tile / split-free deterministic reductions across decode/prefill/mixed. */
    VEGA_STEP_FLAG_BATCH_INVARIANT = 1u << 0,
    /* Enforce strict per-query causal `idx_pooled` during multi-token chunks/verify windows. */
    VEGA_STEP_FLAG_CAUSAL_IDX_POOLED = 1u << 1,
    /* Record per-layer ReplaySSM + PLE + QSA indexer inputs into `VegaStageContext::replay_*`. */
    VEGA_STEP_FLAG_RECORD_REPLAY = 1u << 2
};

typedef void* VegaStreamHandle;
typedef void* VegaEventHandle;
typedef void* VegaGraphExecHandle;

/* NemoChonk PP=2. The row table and all tensor pointers are device-resident.
 * Rows of each sequence are consecutive, with a separate 4-token page table. */
typedef struct VegaNemoRow {
    uint32_t token, pos, slot, first, count, pages, image, logits, save;
} VegaNemoRow;

typedef struct VegaNemoStep {
    uint32_t stage, rows, mode, max_end, outputs, stride, sequences;
    const uint8_t *embedding, *weights;
    VegaNemoRow *meta; /* draft advances its private rows between passes */
    const uint32_t *pages;
    const float *images;
    uint8_t *kv;
    float *state, *taps, *link, *work, *logits;
    uint32_t *draft_tokens;
} VegaNemoStep;

/* Sizes: embedding, trunk0, trunk1 + MTP, vision, forward scratch, vision scratch. */
VegaStatus vegart_nemo_sizes(uint64_t sizes[6]);
// profile: bit 0 shares routed expert weights, bit 1 keeps activations in LDS,
// bit 2 selects one-wave Q8 rows and four-row vocabulary head tiles in decode,
// bit 3 packs the output of mixing RMS norms for the next projection (<= 16 rows).
VegaStatus vegart_nemo_forward_profile(const VegaNemoStep *step, uint32_t profile, VegaStreamHandle stream);
VegaStatus vegart_nemo_forward(const VegaNemoStep *step, VegaStreamHandle stream);
/* Optimized Pixtral uses two 128 MiB pinned host layers and a private copy stream. */
/* Resume at a layer boundary in the same scratch. Layer 0 includes
 * patch embedding and a slice ending at 30 includes the projector.
 * An optional resident pinned tower copy (null to disable) of resident_bytes
 * is filled on first use; *resident_valid counts its valid prefix. */
VegaStatus vegart_nemo_vision_slice(const uint8_t *weights, uint8_t *staging, size_t staging_bytes,
                                    uint8_t *resident, size_t resident_bytes, size_t *resident_valid,
                                    void *scratch, const float *pixels, uint32_t width, uint32_t height,
                                    float *output, VegaStreamHandle stream, uint32_t begin, uint32_t end);
VegaStatus vegart_nemo_vision_tiled(const uint8_t *host_weights, uint8_t *staging, size_t staging_bytes,
                                    uint8_t *resident, size_t resident_bytes, size_t *resident_valid,
                                    void *scratch, const float *host_pixels, uint32_t width, uint32_t height,
                                    float *host_output, VegaStreamHandle stream);
/* staging is a caller-owned pinned host layer (128 MiB), distinct from device scratch. */
VegaStatus vegart_nemo_vision_staged(const uint8_t *host_weights, uint8_t *staging, size_t staging_bytes,
                                    uint8_t *resident, size_t resident_bytes, size_t *resident_valid,
                                    void *scratch, const float *host_pixels, uint32_t width, uint32_t height,
                                    float *host_output, VegaStreamHandle stream);

typedef enum VegaMemcpyKind {
    VEGA_MEMCPY_H2D = 0,
    VEGA_MEMCPY_D2H = 1,
    VEGA_MEMCPY_D2D = 2
} VegaMemcpyKind;

typedef enum VegaBatchKind {
    VEGA_BATCH_DECODE = 0,  /* Pure decode/verify (monolithic per-stage hipGraphExec_t) */
    VEGA_BATCH_PREFILL = 1, /* Pure coalesced multi-prompt prefill (C = 2048) */
    VEGA_BATCH_MIXED = 2    /* Sarathi mixed batch: [0..num_decode_seqs) decode + [num_decode_seqs..num_seqs) prefill */
} VegaBatchKind;

/* Non-decode sweeps with `total_tokens >= VEGA_DENSE_PREFILL_MIN_TOKENS` run the rocBLAS dense GEMM,
 * multiseq QSA attention and chunked GDN WY paths; smaller sweeps (and all decode) run the Q8_1
 * paths. The two produce different logits, so a sweep holding more than one sequence must stay
 * below this bound to keep every sequence's logits identical to running it alone. */
#define VEGA_DENSE_PREFILL_MIN_TOKENS 64

/* Fixed device-side parameter buffer read by stage forward passes and monolithic hipGraphExec_t replays.
 *
 * For VEGA_BATCH_MIXED, sequences are contiguously partitioned:
 *   - slices [0 .. num_decode_seqs): decode/verify windows (per-token logits + rollback state)
 *   - slices [num_decode_seqs .. num_seqs): fair-share prefill chunks (final logits + checkpoints)
 * All `total_tokens` share ONE MoE / dense / HC sweep across Stage 0 -> StageLink -> Stage 1.
 *
 * Output Logit Packing:
 *   - `output_row_indices[0..num_output_rows)` selects exact token indices in `0..total_tokens`
 *     that execute the Stage 1 LM head (avoiding dense `[total_tokens, vocab]` FP32 allocation).
 *   - Row `r` writes `vocab_size` floats starting at `logits_out + (size_t)r * logits_stride`.
 *   - Caller guarantees `(uint64_t)num_output_rows * logits_stride <= logits_capacity_elems`.
 */
typedef struct VegaStageStepParams {
    uint32_t abi_version;            /* Must equal VEGART_FFI_ABI_VERSION */
    uint32_t struct_size;            /* Must equal sizeof(VegaStageStepParams) */
    uint32_t stage_id;               /* 0 = GPU 0 (layers 0..split), 1 = GPU 1 (layers split..N) */
    uint32_t batch_kind;             /* VegaBatchKind: 0 = decode, 1 = prefill, 2 = mixed */
    uint32_t param_block_idx;        /* Parameter ring slot index (for overlapped graph replays) */
    uint32_t flags;                  /* Bitmask of VEGA_STEP_FLAG_* */
    uint32_t num_decode_seqs;        /* Leading decode/verify slices (== num_seqs for DECODE, 0 for PREFILL) */
    uint32_t total_tokens;           /* Total tokens across all sequences in this launch */
    uint32_t num_seqs;               /* Total sequences packed in this launch (decode + prefill) */
    uint32_t num_output_rows;        /* Number of rows in `output_row_indices` written to `logits_out` */
    uint32_t logits_stride;          /* Stride in FP32 elements between consecutive rows in `logits_out` */
    uint32_t num_checkpoints;        /* Number of mid-/end-of-chunk checkpoints to capture */
    uint64_t logits_capacity_elems;  /* Total FP32 element capacity of `logits_out` */
    uint64_t gdn_snapshot_bytes;     /* Expected byte size of one stage GDN snapshot */
    uint64_t tap_snapshot_bytes;     /* Expected byte size of one stage DFlash2 tap snapshot */
    uint64_t tail_idx_bytes;         /* Expected byte size of one trailing page `idx_pooled` snapshot */

    const uint32_t* seq_offsets;            /* [num_seqs + 1] token prefix sums */
    const uint32_t* seq_pos;                /* [num_seqs] starting logical token positions */
    const uint16_t* slot_ids;               /* [num_seqs] GDN + DFlash2 active slot IDs */
    const uint8_t* compute_final_logits;    /* [num_seqs] 1 if sequence requests final-token logits */
    const uint32_t* output_row_indices;     /* [num_output_rows] token indices routed through LM head */
    const uint32_t* page_table;             /* Flat hardware PageId table (page_size=4, block*16+sub) */
    const uint32_t* pt_offsets;             /* [num_seqs + 1] offsets into page_table */
    const uint32_t* token_ids;              /* [total_tokens] input vocabulary token IDs */
    const void* ple_staging;                /* Compact IQ4_NL PLE rows for [total_tokens] */
    void* hidden_io;                        /* Stage 0 output / Stage 1 input hidden buffer */
    void* tap_out;                          /* DFlash2 layer tap capture buffer ({5,15} or {25,35,45}) */
    float* logits_out;                      /* Stage 1 packed output logits (NULL on Stage 0) */

    /* Prefill checkpoint capture descriptors & caller-owned output slabs (NULL when num_checkpoints==0). */
    const uint32_t* checkpoint_seq_indices; /* [num_checkpoints] sequence index in 0..num_seqs */
    const uint32_t* checkpoint_prefix_lens; /* [num_checkpoints] exact logical prefix length */
    void* checkpoint_gdn_out;               /* [num_checkpoints * gdn_snapshot_bytes] */
    void* checkpoint_tap_out;               /* [num_checkpoints * tap_snapshot_bytes] */

    /* Optional per-decode-row rollback snapshots (NULL when using device ReplaySSM ring). */
    void* post_token_gdn_out;               /* [decode_tokens * gdn_snapshot_bytes] or NULL */
    void* post_token_tap_out;               /* [decode_tokens * tap_snapshot_bytes] or NULL */
    void* post_token_tail_idx_out;          /* [decode_tokens * tail_idx_bytes] or NULL */

    /* Device-resident ReplaySSM GDN rollback ring + per-slot cursors (optional; NULL if host snapshots used). */
    void* gdn_rollback_ring;
    uint32_t* gdn_ring_cursors;

    /* Sticky device-side atomic status/NaN mailbox (0 = OK, non-zero = VEGA_ERR_*). Checked after graph replay. */
    uint32_t* device_error_mailbox;

    /* Optional multimodal Stage 0 vision embedding override & QSA Interleaved M-RoPE (`NULL` for text-only!). */
    const float* vision_embd;               /* [n_vision_rows * n_embd] FP32 embeddings on GPU 0, or NULL */
    const int32_t* tok_vision_row;          /* [total_tokens] index into vision_embd (-1 = text token), or NULL */
    const uint32_t* tok_mrope_pos;          /* [total_tokens * 3] (pos_t, pos_h, pos_w) per token, or NULL */
    const uint32_t* tok_idx_mrope_pos;      /* [total_tokens * 3] (pos_t, pos_h, pos_w) of page-start token, or NULL */

    /* M16 coalesced multi-prompt prefill (ABI v5; 0 / NULL = off, PREFILL sweeps only). A coalesced sweep packs
     * one solo micro-chunk ("segment") of each of several prompts, one sequence per segment, so that every
     * segment's outputs and slot state are bitwise identical to its solo sweep:
     *   - `class_tokens` (1..total_tokens; below VEGA_DENSE_PREFILL_MIN_TOKENS only when total_tokens is too):
     *     every n_tok-dependent kernel choice (rocBLAS vs mmvq, MMQ vs rocBLAS, rocBLAS HC, split-4 HC down,
     *     small-batch vs tiled MoE, GDN / QSA kernel variants) is made as for a solo sweep of `class_tokens`
     *     tokens. The caller packs only segments whose solo sweeps make identical choices on this stage
     *     (`vegart_stage_prefill_class_signature`).
     *   - `num_row_segments > 1`: `row_segment_lens` (host array summing to total_tokens, one entry per sequence
     *     in order) splits the sweep; every rocBLAS GEMM runs once per segment with that solo sweep's shape and
     *     solution, and QSA indexer page scoring runs once per segment as a single-sequence launch. */
    uint32_t class_tokens;
    uint32_t num_row_segments;
    const uint32_t* row_segment_lens;
} VegaStageStepParams;

/* Per-slot token slice descriptor for batched multi-slot DFlash2 context KV updates. */
typedef struct VegaDFlash2CtxUpdateItem {
    uint16_t slot_id;
    uint16_t reserved;
    uint32_t tok_lo;
    uint32_t n_tok;
    uint32_t start_pos;
} VegaDFlash2CtxUpdateItem;

/* Batched multi-slot ragged-width DFlash2 drafter descriptor (runs on Stage 1). */
typedef struct VegaDFlash2DraftDesc {
    uint32_t abi_version;               /* Must equal VEGART_FFI_ABI_VERSION */
    uint32_t struct_size;               /* Must equal sizeof(VegaDFlash2DraftDesc) */
    uint32_t num_slots;                 /* Active slots in this carrier group */
    uint32_t max_draft_tokens_per_slot; /* Row stride in `out_draft_tokens` / `out_draft_probs` */
    const uint32_t* draft_tokens_per_slot; /* [num_slots] per-slot requested draft count (<= max) */
    const uint16_t* slot_ids;           /* [num_slots] */
    const uint32_t* seed_tokens;        /* [num_slots] */
    const uint32_t* next_positions;     /* [num_slots] logical position of first draft token */
    const uint64_t* rng_seeds;          /* [num_slots] Philox seed for stochastic drafting (or NULL) */
    const void* tap_rings;              /* Device tap ring pool base */
    uint32_t* out_draft_tokens;         /* [num_slots * max_draft_tokens_per_slot] */
    uint32_t* out_draft_counts;         /* [num_slots] actual drafted tokens produced per slot */
    float* out_draft_probs;             /* Optional; NULL in greedy mode */
    /* Optional per-slot stochastic drafting (host arrays; NULL temperatures = greedy argmax walk).
     * Slots with temperature > 0 sample each position from the candidate proposal `q`
     * (temperature / top_k / top_p over the 16 selector scores) and condition the next
     * position on the sampled token. */
    const float* temperatures;          /* [num_slots] (<= 0 = greedy) or NULL */
    const float* top_ps;                /* [num_slots] or NULL (= 1.0) */
    const uint32_t* top_ks;             /* [num_slots] or NULL (= 0, disabled) */
    /* Optional proposal output (device): 16 candidates per drafted position, one-hot for greedy slots.
     * Row `(s * max_draft_tokens_per_slot + i) * 16 + j`; weights are normalized by their FP64 sum. */
    uint32_t* out_draft_q_toks;         /* [num_slots * max_draft_tokens_per_slot * 16] or NULL */
    float* out_draft_q_probs;           /* [num_slots * max_draft_tokens_per_slot * 16] or NULL */
} VegaDFlash2DraftDesc;

/* `VegaSpecVerifyStats.flags` bits. */
enum {
    VEGA_VERIFY_STAT_VALID = 1u << 0,         /* Row ran exact Leviathan verification (stats below are set) */
    VEGA_VERIFY_STAT_ACCEPTED = 1u << 1,      /* Draft accepted (`out_tokens[r] == draft_tokens[r]`) */
    VEGA_VERIFY_STAT_SIBLING_RANK2 = 1u << 2, /* Rejected; residual token == best q candidate other than d */
    VEGA_VERIFY_STAT_SIBLING_RANK3 = 1u << 3  /* Rejected; residual token == 2nd-best q candidate other than d */
};

/* Telemetry for one Leviathan-verified speculative row (read-only side output; it never influences
 * the sampled token, uniforms or logprob). q ranks order the 16 proposal slots by weight desc,
 * slot asc; a token repeated across slots counts once. `q_top1_mass` vs `p_mass_q_top1` tells
 * whether the proposal is over-confident (q > p on its own top token) or under-confident, and
 * `p_mass_q_support` is the ceiling any reweighting of the same 16 candidates could reach. */
#define VEGA_VERIFY_CF_TEMPS 8u
/* Counterfactual proposals of `VegaSpecVerifyStats.cf_overlap`: the stored q re-tempered to
 * `T_draft * r` for r in {0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5} (`q' ∝ q^(1/r)`, exact for a
 * softmax over the same 16 candidate scores), each untruncated and cut at the row's top_p. */
typedef struct VegaSpecVerifyStats {
    float overlap_sum;      /* sum_x min(p(x), q(x)) = exact acceptance probability of this row */
    float p_mass_q_top1;    /* target p mass on q's rank-1 token */
    float p_mass_q_top2;    /* target p mass on q's rank-1..2 tokens */
    float p_mass_q_top3;    /* target p mass on q's rank-1..3 tokens */
    float q_top1_mass;      /* proposal q mass on q's rank-1 token (normalized by the FP64 q sum) */
    float p_mass_q_support; /* target p mass on every token with q(x) > 0 */
    uint32_t flags;         /* VEGA_VERIFY_STAT_* bits (0 = row not Leviathan-verified) */
    uint32_t reserved;      /* Written as 0 */
    /* sum_x min(p(x), q'(x)) for each counterfactual q': [2 * i] untruncated, [2 * i + 1] cut to the
     * shortest rank prefix reaching the row's top_p. Exact only when the stored q kept every candidate
     * (draft top_p 1.0); a q already cut keeps its zeros. Same context and p as the real row, so the
     * calibration grid is compared paired, without session-to-session content variance. */
    float cf_overlap[2 * VEGA_VERIFY_CF_TEMPS];
} VegaSpecVerifyStats;

/* GPU-resident batched sampling + packed grammar masking + Philox position-keyed RNG descriptor. */
typedef struct VegaSampleDesc {
    uint32_t abi_version;           /* Must equal VEGART_FFI_ABI_VERSION */
    uint32_t struct_size;           /* Must equal sizeof(VegaSampleDesc) */
    uint32_t num_rows;              /* Number of logit rows to sample */
    uint32_t vocab_size;            /* Vocabulary width */
    uint32_t logits_stride;         /* Stride in FP32 elements between rows */
    uint32_t reserved;              /* Must be 0 */
    const float* logits;            /* [num_rows * logits_stride] device FP32 logits */
    const uint32_t* grammar_bitmasks; /* Optional packed [num_rows * ceil(vocab_size/32)] bitmasks, or NULL */
    const float* temperatures;      /* [num_rows] (0.0 = greedy) */
    const float* top_ps;            /* [num_rows] */
    const uint32_t* top_ks;         /* [num_rows] */
    const uint64_t* philox_seeds;   /* [num_rows] per-request RNG seed */
    const uint32_t* logical_positions; /* [num_rows] logical token position for Gumbel-max Philox key */
    uint32_t* out_tokens;           /* [num_rows] sampled token IDs */
    float* out_token_logprobs;      /* [num_rows] exact logprob of sampled token (optional, may be NULL) */
    uint32_t* device_error_mailbox; /* Sticky atomic NaN/Inf error mailbox */
    /* Optional exact Leviathan verification of DFlash2 drafts on stochastic rows (all NULL = plain
     * sampling). Row r with `draft_tokens[r] != 0xFFFFFFFF` accepts the draft with probability
     * min(1, p(d) / q(d)) and otherwise samples the residual max(0, p - q), so
     * `out_tokens[r] == draft_tokens[r]` iff the draft was accepted. */
    const uint32_t* draft_tokens;   /* [num_rows] draft token, 0xFFFFFFFF = no draft */
    const uint32_t* draft_q_toks;   /* [num_rows * 16] proposal candidate tokens */
    const float* draft_q_probs;     /* [num_rows * 16] proposal weights (normalized by their FP64 sum) */
    /* Optional device output (NULL = off): one VegaSpecVerifyStats per row, zeroed for rows that are
     * not Leviathan-verified. Copied to host with `out_tokens`; adds no synchronization. */
    VegaSpecVerifyStats* out_verify_stats;
} VegaSampleDesc;

/* --- Device, Memory & Pinned Host RAM --- */
VegaStatus vegart_device_count(int32_t* out_count);
VegaStatus vegart_set_device(int32_t device_ordinal);
VegaStatus vegart_stage_quiesce(int32_t device_ordinal);
/* Free / total VRAM of `device_ordinal` in bytes (`hipMemGetInfo`), for startup L1 pool sizing. */
VegaStatus vegart_device_mem_info(int32_t device_ordinal, size_t* out_free, size_t* out_total);
VegaStatus vegart_malloc(int32_t device_ordinal, size_t bytes, void** out_ptr);
VegaStatus vegart_memset_zero(int32_t device_ordinal, void* ptr, size_t bytes);
VegaStatus vegart_free(int32_t device_ordinal, void* ptr);
VegaStatus vegart_host_malloc_pinned(size_t bytes, void** out_ptr);
VegaStatus vegart_host_free_pinned(void* ptr);
VegaStatus vegart_memcpy_async(
    void* dst,
    const void* src,
    size_t bytes,
    int32_t kind,
    VegaStreamHandle stream
);

/* --- Streams, Events & Monolithic Stage Graphs --- */
VegaStatus vegart_nemo_masked_stream(int32_t device, uint32_t cus, VegaStreamHandle* out);
VegaStatus vegart_stream_create(int32_t device_ordinal, uint32_t flags, VegaStreamHandle* out_stream);
VegaStatus vegart_stream_destroy(VegaStreamHandle stream);
VegaStatus vegart_stream_sync(VegaStreamHandle stream);
VegaStatus vegart_event_create(int32_t device_ordinal, VegaEventHandle* out_event);
/* Timing-enabled event for GPU stage telemetry (`vegart_event_create` disables timing). */
VegaStatus vegart_event_create_timed(int32_t device_ordinal, VegaEventHandle* out_event);
VegaStatus vegart_event_destroy(VegaEventHandle event);
VegaStatus vegart_event_record(VegaEventHandle event, VegaStreamHandle stream);
VegaStatus vegart_event_query(VegaEventHandle event, int32_t* out_complete);
VegaStatus vegart_event_sync(VegaEventHandle event);
VegaStatus vegart_stream_wait_event(VegaStreamHandle stream, VegaEventHandle event);
/* Non-blocking GPU time between two completed timing events on one device. Returns
 * VEGA_ERR_NOT_READY (never waits) while either event is still pending. */
VegaStatus vegart_event_elapsed_ms(VegaEventHandle start, VegaEventHandle end, float* out_ms);

VegaStatus vegart_graph_begin_capture(VegaStreamHandle stream);
VegaStatus vegart_graph_end_capture(VegaStreamHandle stream, VegaGraphExecHandle* out_graph);
/* Ends capture and, when the captured graph is a linear chain of at least 4 * head_nodes nodes, instantiates it as
 * two graphs: *out_head = the first head_nodes nodes, *out_tail = the rest (launch head, then tail, on one stream;
 * identical work in identical order). Otherwise (or head_nodes == 0) *out_head = the whole graph and
 * *out_tail = NULL. *out_total_nodes (optional) receives the captured node count. */
VegaStatus vegart_graph_end_capture_split(VegaStreamHandle stream, uint32_t head_nodes,
                                          VegaGraphExecHandle* out_head, VegaGraphExecHandle* out_tail,
                                          uint32_t* out_total_nodes);
VegaStatus vegart_graph_launch(VegaGraphExecHandle graph, VegaStreamHandle stream);
VegaStatus vegart_graph_destroy(VegaGraphExecHandle graph);

/* --- Per-Stage rocBLAS Handle Lifecycle (FP16 Prefill GEMMs with FP32 Accumulate) --- */
VegaStatus vegart_rocblas_create(int32_t device_ordinal, void** out_handle);
VegaStatus vegart_rocblas_destroy(int32_t device_ordinal, void* handle);

/* --- Core Stage Execution, DFlash2, GPU Sampling & CoW/HiCache DMA Entry Points --- */
VegaStatus vegart_stage0_forward(
    const void* stage0_weights,
    const VegaStageStepParams* params,
    VegaStreamHandle stream
);
VegaStatus vegart_stage1_forward(
    const void* stage1_weights,
    const VegaStageStepParams* params,
    VegaStreamHandle stream
);
/* M16: 64-bit signature of every n_tok-dependent kernel choice a solo PREFILL sweep of `n_tok` tokens makes on
 * this stage. Segments whose sizes have equal signatures on both stages may share one coalesced sweep with
 * `class_tokens` set to any of their sizes (see `VegaStageStepParams::class_tokens`). */
VegaStatus vegart_stage_prefill_class_signature(const void* stage_weights, uint32_t n_tok, uint64_t* out_signature);
VegaStatus vegart_stage_save_restore_idx_page(
    const void* stage_weights,
    uint32_t hw_page,
    void* backup_buf,
    int32_t is_restore,
    VegaStreamHandle stream
);
VegaStatus vegart_stage_backup_slot_state(
    const void* stage_weights,
    uint16_t slot_id,
    uint32_t hw_page,
    void* gdn_backup_slot,
    size_t gdn_bytes,
    void* ple_backup_slot,
    size_t ple_bytes,
    void* qsa_tails_backup_slot,
    size_t qsa_tails_bytes,
    void* qsa_dead_backup_slot,
    size_t qsa_dead_bytes,
    void* idx_page_backup_slot,
    int32_t is_restore,
    VegaStreamHandle stream
);
VegaStatus vegart_stage_replay_rollback(
    const void* stage_weights,
    uint16_t slot_id,
    uint32_t tok_lo,
    uint32_t n_keep,
    uint32_t start_pos,
    uint32_t mrope_delta,
    const uint32_t* page_table_dev,
    uint32_t page_table_len,
    VegaStreamHandle stream
);
VegaStatus vegart_dflash2_context_update(
    const void* dflash2_weights,
    uint16_t slot_id,
    uint32_t tok_lo,
    uint32_t total_batch_tokens,
    uint32_t n_tok,
    uint32_t start_pos,
    const float* stage0_taps,
    const float* stage1_taps,
    VegaStreamHandle stream
);
VegaStatus vegart_dflash2_context_update_batch(
    const void* dflash2_weights,
    uint32_t num_items,
    const VegaDFlash2CtxUpdateItem* items,
    uint32_t total_batch_tokens,
    const float* stage0_taps,
    const float* stage1_taps,
    VegaStreamHandle stream
);
VegaStatus vegart_dflash2_draft_batch(
    const void* dflash2_weights,
    const VegaDFlash2DraftDesc* desc,
    VegaStreamHandle stream
);
VegaStatus vegart_dflash2_upload_draft_graph_args(
    const void* dflash2_weights,
    uint32_t num_slots,
    const uint16_t* slot_ids,
    const uint32_t* seed_tokens,
    const uint32_t* next_positions,
    const float* temperatures,      /* [num_slots] host or NULL (greedy) */
    const float* top_ps,            /* [num_slots] host or NULL */
    const uint32_t* top_ks,         /* [num_slots] host or NULL */
    const uint64_t* rng_seeds,      /* [num_slots] host or NULL */
    void* pinned_staging_host,
    uint32_t* out_n_splits,
    VegaStreamHandle stream
);
/* Process-wide DFlash2 proposal (`q`) calibration. Lossless at any setting: the verifier runs exact
 * Leviathan acceptance against the stored FP32 `q`, so only the acceptance rate changes.
 *   - Draft row `i` (draft depth `i`) samples at `request_temp * clamp(temp_scale * depth_temp_scales[i],
 *     0.25, 4.0)` (greedy slots stay greedy).
 *   - `draft_top_p <= 0` inherits the request `top_p` (applied over the 16 candidates' mass);
 *     `draft_top_p` in `(0, 1]` replaces it for the draft only (`1.0` = keep all 16 candidates).
 * `vegart_dflash2_set_draft_calibration` sets the base (from `[speculative]`); the file named by
 * `VEGART_SPEC_TUNING_FILE` overrides it at runtime (`df2_temp_scale=`, `df2_depth_temp_scales=`,
 * `df2_draft_top_p=`), re-checked by `stat` mtime at most every 500 ms. */
#define VEGA_DF2_CAL_DEPTHS 8u
typedef struct VegaDf2DraftCalibration {
    float temp_scale;
    float depth_temp_scales[VEGA_DF2_CAL_DEPTHS];
    float draft_top_p;
} VegaDf2DraftCalibration;
VegaStatus vegart_dflash2_set_draft_calibration(const VegaDf2DraftCalibration* cal);
/* Effective calibration (base + tuning-file overrides, sanitized) as the next draft will use it. */
VegaStatus vegart_dflash2_get_draft_calibration(VegaDf2DraftCalibration* out);
VegaStatus vegart_dflash2_draft_batch_graph_body(
    const void* dflash2_weights,
    uint32_t num_slots,
    uint32_t draft_tokens_per_slot,
    uint32_t n_splits,
    uint32_t* out_draft_tokens,
    uint32_t* out_draft_q_toks,     /* [num_slots * draft_tokens_per_slot * 16] or NULL */
    float* out_draft_q_probs,       /* [num_slots * draft_tokens_per_slot * 16] or NULL */
    VegaStreamHandle stream
);
VegaStatus vegart_gpu_sample_batch(
    const VegaSampleDesc* desc,
    VegaStreamHandle stream
);
/* Device params: min_p float bits, uncapped flag, uniform low/high words.
 * An output of UINT32_MAX requests dense CPU sampling for that sequence. */
/* One dense Nano row, count device IDs (1..128), output status + count FP32 words.
 * Status must be zero on entry. Checks every vocabulary entry, including masked IDs. */
VegaStatus vegart_nemo_labels(
    const float* logits, const uint32_t* ids, uint32_t count,
    uint32_t* output, VegaStreamHandle stream
);
VegaStatus vegart_nemo_sample(
    const VegaSampleDesc* desc, const uint32_t* params,
    void* scratch, size_t scratch_bytes, VegaStreamHandle stream
);
VegaStatus vegart_gpu_sample_batch_fast(
    const VegaSampleDesc* desc,
    void* scratch,
    size_t scratch_bytes,
    VegaStreamHandle stream
);
VegaStatus vegart_cow_copy_partial_block(
    int32_t device_ordinal,
    void* kv_pool_base,
    uint32_t src_block_id,
    uint32_t dst_block_id,
    uint32_t valid_tokens,
    VegaStreamHandle stream
);
VegaStatus vegart_gdn_snapshot_d2h(
    int32_t device_ordinal,
    const void* gdn_slots_base,
    uint16_t slot_id,
    void* host_pinned_dst,
    size_t bytes,
    VegaStreamHandle copy_stream
);
VegaStatus vegart_gdn_restore_h2d(
    int32_t device_ordinal,
    void* gdn_slots_base,
    uint16_t slot_id,
    const void* host_pinned_src,
    size_t bytes,
    VegaStreamHandle copy_stream
);
/* H2D of bytes [offset, offset + bytes) of slot slot_id's slot_bytes-sized GDN state. */
VegaStatus vegart_gdn_restore_h2d_range(
    int32_t device_ordinal,
    void* gdn_slots_base,
    uint16_t slot_id,
    size_t slot_bytes,
    size_t offset,
    const void* host_pinned_src,
    size_t bytes,
    VegaStreamHandle copy_stream
);
VegaStatus vegart_kv_block_d2h(
    int32_t device_ordinal,
    const void* kv_pool_base,
    uint32_t block_id,
    void* host_pinned_dst,
    size_t block_bytes,
    VegaStreamHandle copy_stream
);
VegaStatus vegart_kv_block_h2d(
    int32_t device_ordinal,
    void* kv_pool_base,
    uint32_t block_id,
    const void* host_pinned_src,
    size_t block_bytes,
    VegaStreamHandle copy_stream
);

/* --- Elastic GPU 0 Vision Tower (Qwen3-VL / qwen3vl_merger, 27-layer ViT + 2x2 Merger) --- */
typedef struct VegaVisionLayerWeights {
    const uint16_t* qkv_w_f16;   /* [3 * width, width] FP16 */
    const float* qkv_b_f32;      /* [3 * width] FP32 */
    const uint16_t* o_w_f16;     /* [width, width] FP16 */
    const float* o_b_f32;        /* [width] FP32 */
    const uint16_t* up_w_f16;    /* [ffn, width] FP16 */
    const float* up_b_f32;       /* [ffn] FP32 */
    const uint16_t* down_w_f16;  /* [width, ffn] FP16 */
    const float* down_b_f32;     /* [width] FP32 */
    const float* ln1_w_f32;      /* [width] FP32 */
    const float* ln1_b_f32;      /* [width] FP32 */
    const float* ln2_w_f32;      /* [width] FP32 */
    const float* ln2_b_f32;      /* [width] FP32 */
} VegaVisionLayerWeights;

typedef struct VegaVisionContext {
    uint32_t abi_version;        /* Must equal VEGART_FFI_ABI_VERSION */
    uint32_t struct_size;        /* Must equal sizeof(VegaVisionContext) */
    int32_t device_ordinal;      /* GPU 0 */
    uint32_t n_layers;           /* 27 */
    uint32_t width;              /* 1152 */
    uint32_t heads;              /* 16 */
    uint32_t head_dim;           /* 72 */
    uint32_t ffn;                /* 4304 */
    uint32_t patch;              /* 16 */
    uint32_t merge;              /* 2 */
    uint32_t pos_grid;           /* 48 */
    uint32_t merger_hidden;      /* 4608 */
    uint32_t out_dim;            /* 2560 */
    float eps;                   /* 1e-6 */
    float rope_theta;            /* 10000.0 */
    void* rocblas_handle;        /* Stage 0 rocBLAS handle */
    const uint16_t* patch_w_f16; /* [width, 3 * patch * patch] FP16 (summed temporal taps) */
    const float* patch_b_f32;    /* [width] FP32 */
    const float* pos_embd_f32;   /* [pos_grid * pos_grid, width] FP32 */
    const float* post_ln_w_f32;  /* [width] FP32 */
    const float* post_ln_b_f32;  /* [width] FP32 */
    const uint16_t* mm0_w_f16;   /* [merger_hidden, 4 * width] FP16 */
    const float* mm0_b_f32;      /* [merger_hidden] FP32 */
    const uint16_t* mm2_w_f16;   /* [out_dim, merger_hidden] FP16 */
    const float* mm2_b_f32;      /* [out_dim] FP32 */
    const VegaVisionLayerWeights* layers; /* Host array of [n_layers] device-pointer structs */
    void* scratch_base;          /* GPU 0 vision workspace */
    uint64_t scratch_bytes;      /* Workspace size in bytes */
} VegaVisionContext;

VegaStatus vegart_vision_forward(
    const VegaVisionContext* ctx,
    const float* chw_f32_dev,
    uint32_t width_px,
    uint32_t height_px,
    float* out_embd_dev,
    VegaStreamHandle stream
);

#ifdef __cplusplus
}
#endif

#endif /* VEGART_FFI_H */
