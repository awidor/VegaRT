/*
 * VegaRT Pure C ABI Device, Memory, Stream, Event, Quiesce, Monolithic Graph, & HiCache DMA FFI.
 *
 * Strictly returns VegaStatus (int32_t); NEVER throws C++ exceptions across extern "C".
 */
#include "vegart_ffi.h"
#include "wave64.cuh"

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>

namespace {

inline VegaStatus select_device(int32_t device_ordinal) noexcept {
    if (device_ordinal < 0) return VEGA_ERR_INVALID_ARG;
    return vegart::status_from_hip(hipSetDevice(static_cast<int>(device_ordinal)));
}

/* Instantiate + pre-upload a graph (lazy upload at first launch would add host time to that launch). */
hipGraphExec_t instantiate_uploaded(hipGraph_t graph, hipStream_t stream) noexcept {
    hipGraphExec_t exec = nullptr;
    if (hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != hipSuccess || exec == nullptr) return nullptr;
    if (hipGraphUpload(exec, stream) != hipSuccess) {
        (void) hipGetLastError();
    }
    return exec;
}

/* Topological order of a single-stream capture, which is a linear chain (one root, every node has at most one
 * dependent, every non-root exactly one dependency). Returns false for any other shape. */
bool chain_order(hipGraph_t graph, hipGraphNode_t* order, size_t n) noexcept {
    size_t n_roots = 0;
    if (hipGraphGetRootNodes(graph, nullptr, &n_roots) != hipSuccess || n_roots != 1) return false;
    hipGraphNode_t cur = nullptr;
    n_roots = 1;
    if (hipGraphGetRootNodes(graph, &cur, &n_roots) != hipSuccess || cur == nullptr) return false;
    for (size_t i = 0;; ++i) {
        if (i >= n) return false;
        order[i] = cur;
        size_t n_dep = 0;
        if (hipGraphNodeGetDependentNodes(cur, nullptr, &n_dep) != hipSuccess) return false;
        if (n_dep == 0) return i + 1 == n;
        if (n_dep != 1) return false;
        hipGraphNode_t next = nullptr;
        n_dep = 1;
        if (hipGraphNodeGetDependentNodes(cur, &next, &n_dep) != hipSuccess || next == nullptr) return false;
        size_t n_in = 0;
        if (hipGraphNodeGetDependencies(next, nullptr, &n_in) != hipSuccess || n_in != 1) return false;
        cur = next;
    }
}

/* Clone of `graph` keeping only chain nodes [begin, end). */
hipGraph_t clone_chain_range(hipGraph_t graph, const hipGraphNode_t* order, size_t n, size_t begin,
                             size_t end) noexcept {
    hipGraph_t clone = nullptr;
    if (hipGraphClone(&clone, graph) != hipSuccess || clone == nullptr) return nullptr;
    std::unique_ptr<hipGraphNode_t[]> drop(new (std::nothrow) hipGraphNode_t[n]);
    if (!drop) {
        (void) hipGraphDestroy(clone);
        return nullptr;
    }
    size_t n_drop = 0;
    for (size_t i = 0; i < n; ++i) {
        if (i >= begin && i < end) continue;
        hipGraphNode_t c = nullptr;
        if (hipGraphNodeFindInClone(&c, order[i], clone) != hipSuccess || c == nullptr) {
            (void) hipGraphDestroy(clone);
            return nullptr;
        }
        drop[n_drop++] = c;
    }
    for (size_t i = 0; i < n_drop; ++i) {
        if (hipGraphDestroyNode(drop[i]) != hipSuccess) {
            (void) hipGraphDestroy(clone);
            return nullptr;
        }
    }
    size_t left = 0;
    if (hipGraphGetNodes(clone, nullptr, &left) != hipSuccess || left != end - begin) {
        (void) hipGraphDestroy(clone);
        return nullptr;
    }
    return clone;
}

} /* namespace */

extern "C" {

VegaStatus vegart_device_count(int32_t* out_count) {
    if (out_count == nullptr) return VEGA_ERR_INVALID_ARG;
    int count = 0;
    hipError_t err = hipGetDeviceCount(&count);
    if (err != hipSuccess) return vegart::status_from_hip(err);
    *out_count = static_cast<int32_t>(count);
    return VEGA_OK;
}

VegaStatus vegart_set_device(int32_t device_ordinal) {
    return select_device(device_ordinal);
}

VegaStatus vegart_stage_quiesce(int32_t device_ordinal) {
    VegaStatus st = select_device(device_ordinal);
    if (st != VEGA_OK) return st;
    return vegart::status_from_hip(hipDeviceSynchronize());
}

VegaStatus vegart_device_mem_info(int32_t device_ordinal, size_t* out_free, size_t* out_total) {
    if (out_free == nullptr || out_total == nullptr) return VEGA_ERR_INVALID_ARG;
    *out_free = 0;
    *out_total = 0;
    VegaStatus st = select_device(device_ordinal);
    if (st != VEGA_OK) return st;
    size_t free_b = 0;
    size_t total_b = 0;
    hipError_t err = hipMemGetInfo(&free_b, &total_b);
    if (err != hipSuccess) return vegart::status_from_hip(err);
    *out_free = free_b;
    *out_total = total_b;
    return VEGA_OK;
}

VegaStatus vegart_malloc(int32_t device_ordinal, size_t bytes, void** out_ptr) {
    if (out_ptr == nullptr || bytes == 0) return VEGA_ERR_INVALID_ARG;
    *out_ptr = nullptr;
    VegaStatus st = select_device(device_ordinal);
    if (st != VEGA_OK) return st;
    void* ptr = nullptr;
    hipError_t err = hipMalloc(&ptr, bytes);
    if (err != hipSuccess) return vegart::status_from_hip(err);
    *out_ptr = ptr;
    return VEGA_OK;
}

VegaStatus vegart_memset_zero(int32_t device_ordinal, void* ptr, size_t bytes) {
    if (bytes == 0) return VEGA_OK;
    if (ptr == nullptr) return VEGA_ERR_INVALID_ARG;
    VegaStatus st = select_device(device_ordinal);
    if (st != VEGA_OK) return st;
    hipError_t err = hipMemset(ptr, 0, bytes);
    if (err != hipSuccess) return vegart::status_from_hip(err);
    /* Synchronize default stream so hipStreamNonBlocking compute/copy streams cannot race this zero-fill. */
    return vegart::status_from_hip(hipStreamSynchronize(nullptr));
}

VegaStatus vegart_free(int32_t device_ordinal, void* ptr) {
    if (ptr == nullptr) return VEGA_OK;
    VegaStatus st = select_device(device_ordinal);
    if (st != VEGA_OK) return st;
    return vegart::status_from_hip(hipFree(ptr));
}

VegaStatus vegart_host_malloc_pinned(size_t bytes, void** out_ptr) {
    if (out_ptr == nullptr || bytes == 0) return VEGA_ERR_INVALID_ARG;
    *out_ptr = nullptr;
    void* ptr = nullptr;
    /* Portable pinned host RAM for dual-MI50 PP=2 StageLink + L2 HiCache DMA. */
    hipError_t err = hipHostMalloc(&ptr, bytes, hipHostMallocPortable | hipHostMallocCoherent);
    if (err != hipSuccess) {
        (void) hipGetLastError();
        err = hipHostMalloc(&ptr, bytes, hipHostMallocDefault);
    }
    if (err != hipSuccess) return vegart::status_from_hip(err);
    *out_ptr = ptr;
    return VEGA_OK;
}

VegaStatus vegart_host_free_pinned(void* ptr) {
    if (ptr == nullptr) return VEGA_OK;
    return vegart::status_from_hip(hipHostFree(ptr));
}

VegaStatus vegart_memcpy_async(void* dst, const void* src, size_t bytes, int32_t kind, VegaStreamHandle stream) {
    if (bytes == 0) return VEGA_OK;
    if (dst == nullptr || src == nullptr) return VEGA_ERR_INVALID_ARG;
    hipMemcpyKind hk = hipMemcpyDefault;
    switch (kind) {
        case VEGA_MEMCPY_H2D: hk = hipMemcpyHostToDevice; break;
        case VEGA_MEMCPY_D2H: hk = hipMemcpyDeviceToHost; break;
        case VEGA_MEMCPY_D2D: hk = hipMemcpyDeviceToDevice; break;
        default: return VEGA_ERR_INVALID_ARG;
    }
    return vegart::status_from_hip(
        hipMemcpyAsync(dst, src, bytes, hk, static_cast<hipStream_t>(stream))
    );
}

VegaStatus vegart_nemo_masked_stream(int32_t device, uint32_t cus, VegaStreamHandle* out) {
    if (!out || !cus || cus > 60) return VEGA_ERR_INVALID_ARG;
    *out = nullptr;
    VegaStatus rc = select_device(device);
    if (rc != VEGA_OK) return rc;
    int count = 0;
    if (hipDeviceGetAttribute(&count, hipDeviceAttributeMultiprocessorCount, device) != hipSuccess ||
        count != 60) return VEGA_ERR_INVALID_ARG;
    uint32_t mask[2] = {}, actual[2] = {};
    for (uint32_t i = 0; i < cus; ++i) mask[i / 32] |= 1u << (i % 32);
    hipStream_t stream = nullptr;
    hipError_t error = hipExtStreamCreateWithCUMask(&stream, 2, mask);
    if (error != hipSuccess) return vegart::status_from_hip(error);
    error = hipExtStreamGetCUMask(stream, 2, actual);
    if (error != hipSuccess || mask[0] != actual[0] || mask[1] != actual[1]) {
        (void)hipStreamDestroy(stream);
        return VEGA_ERR_HIP_RUNTIME;
    }
    *out = static_cast<VegaStreamHandle>(stream);
    return VEGA_OK;
}

VegaStatus vegart_stream_create(int32_t device_ordinal, uint32_t flags, VegaStreamHandle* out_stream) {
    if (out_stream == nullptr) return VEGA_ERR_INVALID_ARG;
    *out_stream = nullptr;
    VegaStatus st = select_device(device_ordinal);
    if (st != VEGA_OK) return st;
    hipStream_t s = nullptr;
    unsigned int hf = (flags == 0u) ? hipStreamNonBlocking : static_cast<unsigned int>(flags);
    hipError_t err = hipStreamCreateWithFlags(&s, hf);
    if (err != hipSuccess) return vegart::status_from_hip(err);
    *out_stream = static_cast<VegaStreamHandle>(s);
    return VEGA_OK;
}

VegaStatus vegart_stream_destroy(VegaStreamHandle stream) {
    if (stream == nullptr) return VEGA_OK;
    return vegart::status_from_hip(hipStreamDestroy(static_cast<hipStream_t>(stream)));
}

VegaStatus vegart_stream_sync(VegaStreamHandle stream) {
    return vegart::status_from_hip(hipStreamSynchronize(static_cast<hipStream_t>(stream)));
}

VegaStatus vegart_event_create(int32_t device_ordinal, VegaEventHandle* out_event) {
    if (out_event == nullptr) return VEGA_ERR_INVALID_ARG;
    *out_event = nullptr;
    VegaStatus st = select_device(device_ordinal);
    if (st != VEGA_OK) return st;
    hipEvent_t ev = nullptr;
    hipError_t err = hipEventCreateWithFlags(&ev, hipEventDisableTiming);
    if (err != hipSuccess) return vegart::status_from_hip(err);
    *out_event = static_cast<VegaEventHandle>(ev);
    return VEGA_OK;
}

VegaStatus vegart_event_create_timed(int32_t device_ordinal, VegaEventHandle* out_event) {
    if (out_event == nullptr) return VEGA_ERR_INVALID_ARG;
    *out_event = nullptr;
    VegaStatus st = select_device(device_ordinal);
    if (st != VEGA_OK) return st;
    hipEvent_t ev = nullptr;
    hipError_t err = hipEventCreateWithFlags(&ev, hipEventDefault);
    if (err != hipSuccess) return vegart::status_from_hip(err);
    *out_event = static_cast<VegaEventHandle>(ev);
    return VEGA_OK;
}

VegaStatus vegart_event_destroy(VegaEventHandle event) {
    if (event == nullptr) return VEGA_OK;
    return vegart::status_from_hip(hipEventDestroy(static_cast<hipEvent_t>(event)));
}

VegaStatus vegart_event_record(VegaEventHandle event, VegaStreamHandle stream) {
    if (event == nullptr) return VEGA_ERR_INVALID_ARG;
    return vegart::status_from_hip(
        hipEventRecord(static_cast<hipEvent_t>(event), static_cast<hipStream_t>(stream))
    );
}

VegaStatus vegart_event_query(VegaEventHandle event, int32_t* out_complete) {
    if (event == nullptr || out_complete == nullptr) return VEGA_ERR_INVALID_ARG;
    hipError_t err = hipEventQuery(static_cast<hipEvent_t>(event));
    if (err == hipSuccess) {
        *out_complete = 1;
        return VEGA_OK;
    }
    if (err == hipErrorNotReady) {
        *out_complete = 0;
        return VEGA_OK;
    }
    return vegart::status_from_hip(err);
}

VegaStatus vegart_event_sync(VegaEventHandle event) {
    if (event == nullptr) return VEGA_ERR_INVALID_ARG;
    return vegart::status_from_hip(hipEventSynchronize(static_cast<hipEvent_t>(event)));
}

VegaStatus vegart_stream_wait_event(VegaStreamHandle stream, VegaEventHandle event) {
    if (event == nullptr) return VEGA_ERR_INVALID_ARG;
    return vegart::status_from_hip(
        hipStreamWaitEvent(static_cast<hipStream_t>(stream), static_cast<hipEvent_t>(event), 0u)
    );
}

VegaStatus vegart_event_elapsed_ms(VegaEventHandle start, VegaEventHandle end, float* out_ms) {
    if (start == nullptr || end == nullptr || out_ms == nullptr) return VEGA_ERR_INVALID_ARG;
    *out_ms = 0.0f;
    float ms = 0.0f;
    hipError_t err = hipEventElapsedTime(&ms, static_cast<hipEvent_t>(start), static_cast<hipEvent_t>(end));
    if (err == hipErrorNotReady) return VEGA_ERR_NOT_READY;
    if (err != hipSuccess) return vegart::status_from_hip(err);
    *out_ms = ms;
    return VEGA_OK;
}

VegaStatus vegart_graph_begin_capture(VegaStreamHandle stream) {
    if (stream == nullptr) return VEGA_ERR_INVALID_ARG;
    hipError_t err = hipStreamBeginCapture(static_cast<hipStream_t>(stream), hipStreamCaptureModeThreadLocal);
    if (err != hipSuccess) return VEGA_ERR_GRAPH_CAPTURE;
    return VEGA_OK;
}

VegaStatus vegart_graph_end_capture(VegaStreamHandle stream, VegaGraphExecHandle* out_graph) {
    if (stream == nullptr || out_graph == nullptr) return VEGA_ERR_INVALID_ARG;
    *out_graph = nullptr;
    hipGraph_t graph = nullptr;
    hipError_t err = hipStreamEndCapture(static_cast<hipStream_t>(stream), &graph);
    if (err != hipSuccess || graph == nullptr) return VEGA_ERR_GRAPH_CAPTURE;
    hipGraphExec_t exec = nullptr;
    err = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    (void) hipGraphDestroy(graph);
    if (err != hipSuccess || exec == nullptr) return VEGA_ERR_GRAPH_CAPTURE;
    /* Pre-upload graph exec metadata onto the target stream so subsequent hipGraphLaunch calls
     * avoid lazy runtime upload overhead (best-effort; clear any sticky error if unsupported). */
    if (hipGraphUpload(exec, static_cast<hipStream_t>(stream)) != hipSuccess) {
        (void) hipGetLastError();
    }
    *out_graph = static_cast<VegaGraphExecHandle>(exec);
    return VEGA_OK;
}

VegaStatus vegart_graph_end_capture_split(VegaStreamHandle stream, uint32_t head_nodes,
                                          VegaGraphExecHandle* out_head, VegaGraphExecHandle* out_tail,
                                          uint32_t* out_total_nodes) {
    if (stream == nullptr || out_head == nullptr || out_tail == nullptr) return VEGA_ERR_INVALID_ARG;
    *out_head = nullptr;
    *out_tail = nullptr;
    if (out_total_nodes != nullptr) *out_total_nodes = 0u;
    const hipStream_t hs = static_cast<hipStream_t>(stream);
    hipGraph_t graph = nullptr;
    hipError_t err = hipStreamEndCapture(hs, &graph);
    if (err != hipSuccess || graph == nullptr) return VEGA_ERR_GRAPH_CAPTURE;
    size_t n = 0;
    if (hipGraphGetNodes(graph, nullptr, &n) != hipSuccess) n = 0;
    if (out_total_nodes != nullptr) *out_total_nodes = static_cast<uint32_t>(n);

    /* hipGraphLaunch (ROCm 5.7) builds every node's command before the first one reaches the GPU (~0.9 us per
     * node), so an idle GPU waits ~0.5 ms for a 600-node stage graph. A short head graph starts the GPU after
     * `head_nodes` nodes while the tail is submitted behind it on the same stream: same nodes, same order. Any
     * graph that is not a plain chain, or too short to gain, stays whole. */
    if (head_nodes > 0u && n >= 4u * static_cast<size_t>(head_nodes)) {
        std::unique_ptr<hipGraphNode_t[]> order(new (std::nothrow) hipGraphNode_t[n]);
        size_t n_listed = n;
        if (order && hipGraphGetNodes(graph, order.get(), &n_listed) == hipSuccess && n_listed == n &&
            chain_order(graph, order.get(), n)) {
            const size_t k = head_nodes;
            hipGraph_t head = clone_chain_range(graph, order.get(), n, 0, k);
            hipGraph_t tail = (head != nullptr) ? clone_chain_range(graph, order.get(), n, k, n) : nullptr;
            hipGraphExec_t head_exec = (tail != nullptr) ? instantiate_uploaded(head, hs) : nullptr;
            hipGraphExec_t tail_exec = (head_exec != nullptr) ? instantiate_uploaded(tail, hs) : nullptr;
            if (head != nullptr) (void) hipGraphDestroy(head);
            if (tail != nullptr) (void) hipGraphDestroy(tail);
            if (head_exec != nullptr && tail_exec != nullptr) {
                (void) hipGraphDestroy(graph);
                *out_head = static_cast<VegaGraphExecHandle>(head_exec);
                *out_tail = static_cast<VegaGraphExecHandle>(tail_exec);
                return VEGA_OK;
            }
            if (head_exec != nullptr) (void) hipGraphExecDestroy(head_exec);
        }
        (void) hipGetLastError(); /* split not possible: fall back to the whole graph */
    }

    hipGraphExec_t exec = instantiate_uploaded(graph, hs);
    (void) hipGraphDestroy(graph);
    if (exec == nullptr) return VEGA_ERR_GRAPH_CAPTURE;
    *out_head = static_cast<VegaGraphExecHandle>(exec);
    return VEGA_OK;
}

VegaStatus vegart_graph_launch(VegaGraphExecHandle graph, VegaStreamHandle stream) {
    if (graph == nullptr) return VEGA_ERR_INVALID_ARG;
    return vegart::status_from_hip(
        hipGraphLaunch(static_cast<hipGraphExec_t>(graph), static_cast<hipStream_t>(stream))
    );
}

VegaStatus vegart_graph_destroy(VegaGraphExecHandle graph) {
    if (graph == nullptr) return VEGA_OK;
    return vegart::status_from_hip(hipGraphExecDestroy(static_cast<hipGraphExec_t>(graph)));
}

VegaStatus vegart_gdn_snapshot_d2h(int32_t device_ordinal, const void* gdn_slots_base, uint16_t slot_id,
                                   void* host_pinned_dst, size_t bytes, VegaStreamHandle copy_stream) {
    if (bytes == 0) return VEGA_OK;
    if (gdn_slots_base == nullptr || host_pinned_dst == nullptr) return VEGA_ERR_INVALID_ARG;
    VegaStatus st = select_device(device_ordinal);
    if (st != VEGA_OK) return st;
    const uint8_t* src = static_cast<const uint8_t*>(gdn_slots_base) + static_cast<size_t>(slot_id) * bytes;
    return vegart::status_from_hip(
        hipMemcpyAsync(host_pinned_dst, src, bytes, hipMemcpyDeviceToHost, static_cast<hipStream_t>(copy_stream))
    );
}

VegaStatus vegart_gdn_restore_h2d(int32_t device_ordinal, void* gdn_slots_base, uint16_t slot_id,
                                  const void* host_pinned_src, size_t bytes, VegaStreamHandle copy_stream) {
    if (bytes == 0) return VEGA_OK;
    if (gdn_slots_base == nullptr || host_pinned_src == nullptr) return VEGA_ERR_INVALID_ARG;
    VegaStatus st = select_device(device_ordinal);
    if (st != VEGA_OK) return st;
    uint8_t* dst = static_cast<uint8_t*>(gdn_slots_base) + static_cast<size_t>(slot_id) * bytes;
    return vegart::status_from_hip(
        hipMemcpyAsync(dst, host_pinned_src, bytes, hipMemcpyHostToDevice, static_cast<hipStream_t>(copy_stream))
    );
}

VegaStatus vegart_gdn_restore_h2d_range(int32_t device_ordinal, void* gdn_slots_base, uint16_t slot_id,
                                        size_t slot_bytes, size_t offset, const void* host_pinned_src,
                                        size_t bytes, VegaStreamHandle copy_stream) {
    if (bytes == 0) return VEGA_OK;
    if (gdn_slots_base == nullptr || host_pinned_src == nullptr || offset > slot_bytes ||
        bytes > slot_bytes - offset) {
        return VEGA_ERR_INVALID_ARG;
    }
    VegaStatus st = select_device(device_ordinal);
    if (st != VEGA_OK) return st;
    uint8_t* dst = static_cast<uint8_t*>(gdn_slots_base) + static_cast<size_t>(slot_id) * slot_bytes + offset;
    return vegart::status_from_hip(
        hipMemcpyAsync(dst, host_pinned_src, bytes, hipMemcpyHostToDevice, static_cast<hipStream_t>(copy_stream))
    );
}

VegaStatus vegart_kv_block_d2h(int32_t device_ordinal, const void* kv_pool_base, uint32_t block_id,
                               void* host_pinned_dst, size_t block_bytes, VegaStreamHandle copy_stream) {
    if (block_bytes == 0) return VEGA_OK;
    if (kv_pool_base == nullptr || host_pinned_dst == nullptr) return VEGA_ERR_INVALID_ARG;
    VegaStatus st = select_device(device_ordinal);
    if (st != VEGA_OK) return st;
    const uint8_t* src = static_cast<const uint8_t*>(kv_pool_base) + static_cast<size_t>(block_id) * block_bytes;
    return vegart::status_from_hip(
        hipMemcpyAsync(host_pinned_dst, src, block_bytes, hipMemcpyDeviceToHost, static_cast<hipStream_t>(copy_stream))
    );
}

VegaStatus vegart_kv_block_h2d(int32_t device_ordinal, void* kv_pool_base, uint32_t block_id,
                               const void* host_pinned_src, size_t block_bytes, VegaStreamHandle copy_stream) {
    if (block_bytes == 0) return VEGA_OK;
    if (kv_pool_base == nullptr || host_pinned_src == nullptr) return VEGA_ERR_INVALID_ARG;
    VegaStatus st = select_device(device_ordinal);
    if (st != VEGA_OK) return st;
    uint8_t* dst = static_cast<uint8_t*>(kv_pool_base) + static_cast<size_t>(block_id) * block_bytes;
    return vegart::status_from_hip(
        hipMemcpyAsync(dst, host_pinned_src, block_bytes, hipMemcpyHostToDevice, static_cast<hipStream_t>(copy_stream))
    );
}

} /* extern "C" */
