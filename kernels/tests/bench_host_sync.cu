/*
 * VegaRT M13 host critical-path latency probes (dual MI50 in a KVM guest).
 *
 * Splits the decode loop's host round trips into their parts with kernels that publish system-scope flags to
 * fine-grained (coherent) pinned host memory, so the host sees when a kernel actually starts and ends:
 *
 *   rt      - launch -> kernel start -> kernel end -> hipEventQuery / hipStreamSynchronize return, for a 200 us
 *             kernel (launch latency vs completion latency), after 0 and 2 ms of host idle.
 *   graph   - hipGraphLaunch CPU time and launch -> first node start -> last node end for a captured chain of
 *             N tiny kernels (the monolithic per-stage decode graph has ~600 nodes), on an idle stream and
 *             pre-enqueued behind a 5 ms kernel.
 *   xdev    - GPU 0 -> GPU 1 handoff: hipStreamWaitEvent (cross-device event) vs host spin + launch vs a GPU 1
 *             kernel spinning (bounded) on a flag that GPU 0 writes to host memory.
 *   wait    - host -> GPU release: hipStreamWaitValue32 (if supported) and a bounded device spin kernel on a
 *             host-written flag, both pre-enqueued in front of a kernel.
 *
 * Every device-side wait is bounded (timeout in s_memrealtime ticks) and a host watchdog thread releases any
 * pending wait, so the probe can never leave a queue blocked. VRAM use is a few KiB; run beside an idle service.
 *
 *   split   - a captured chain (kernels + D2D copies + memset) split by `vegart_graph_end_capture_split` into a
 *             short head graph and a tail graph: execution order check and launch -> first / last node.
 *
 *   bench_host_sync [--iters=N] [--only=rt,graph,xdev,wait,split]
 *   bench_host_sync --split-check   order / fallback check of vegart_graph_end_capture_split (ctest)
 */
#include "vegart_ffi.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

#define CHECK_HIP(expr)                                                                                  \
    do {                                                                                                 \
        hipError_t _e = (expr);                                                                          \
        if (_e != hipSuccess) {                                                                          \
            std::fprintf(stderr, "HIP error at %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e)); \
            std::exit(1);                                                                                \
        }                                                                                                \
    } while (0)

using Clock = std::chrono::steady_clock;

/* s_memrealtime ticks at 25 MHz on these MI50s (measured: 20,000 ticks = 800 us wall). */
constexpr uint64_t kTicksPerUs = 25;
constexpr uint64_t kWaitTimeoutTicks = 200ull * 1000ull * kTicksPerUs; /* 200 ms */

/* Flag slots in the mapped page (one 64 B line each). */
enum Slot : int { kStart0 = 0, kEnd0 = 16, kStart1 = 32, kEnd1 = 48, kGo = 64, kXFlag = 80, kTimeouts = 96 };

__device__ __forceinline__ void sys_store(uint32_t* p, uint32_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ uint32_t sys_load(const uint32_t* p) {
    return __hip_atomic_load(const_cast<uint32_t*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void busy(uint64_t ticks) {
    const uint64_t t0 = __builtin_amdgcn_s_memrealtime();
    while (__builtin_amdgcn_s_memrealtime() - t0 < ticks) {
        __builtin_amdgcn_s_sleep(1);
    }
}

/* start flag -> busy `ticks` -> end flag (each optional: slot < 0 skips). */
__global__ void flag_busy_kernel(uint32_t* flags, int start_slot, int end_slot, uint32_t seq, uint64_t ticks) {
    if (threadIdx.x == 0 && start_slot >= 0) sys_store(flags + start_slot, seq);
    if (ticks > 0) busy(ticks);
    if (threadIdx.x == 0 && end_slot >= 0) {
        __threadfence_system();
        sys_store(flags + end_slot, seq);
    }
}

/* Bounded device wait until flags[wait_slot] >= seq (wrap-safe), then start flag. */
__global__ void flag_wait_kernel(uint32_t* flags, int wait_slot, int start_slot, uint32_t seq) {
    if (threadIdx.x == 0) {
        const uint64_t t0 = __builtin_amdgcn_s_memrealtime();
        bool ok = false;
        while (__builtin_amdgcn_s_memrealtime() - t0 < kWaitTimeoutTicks) {
            if (static_cast<int32_t>(sys_load(flags + wait_slot) - seq) >= 0) {
                ok = true;
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
        if (!ok) atomicAdd(flags + kTimeouts, 1u);
        if (start_slot >= 0) sys_store(flags + start_slot, seq);
    }
}

double us_since(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

/* Host spin on a flag with a 1 s guard (returns false on timeout). */
bool spin_until(volatile uint32_t* flags, int slot, uint32_t seq) {
    const auto t0 = Clock::now();
    while (static_cast<int32_t>(__atomic_load_n(&flags[slot], __ATOMIC_ACQUIRE) - seq) < 0) {
        if (Clock::now() - t0 > std::chrono::seconds(1)) return false;
    }
    return true;
}

struct Stat {
    const char* name;
    std::vector<double> v;
    void add(double x) { v.push_back(x); }
    double q(double f) const {
        if (v.empty()) return 0.0;
        std::vector<double> s = v;
        std::sort(s.begin(), s.end());
        return s[std::min(s.size() - 1, static_cast<size_t>(f * static_cast<double>(s.size())))];
    }
    void print() const {
        std::printf("    %-44s p10 %8.1f  med %8.1f  p90 %8.1f us\n", name, q(0.1), q(0.5), q(0.9));
    }
};

void idle_host(double us) {
    if (us <= 0.0) return;
    const auto t0 = Clock::now();
    while (us_since(t0, Clock::now()) < us) {
    }
}


/* Timestamp (steady clock ns) at which flags[slot] first equals `want`, polled by a separate thread so the
 * observation is not delayed by a host call in progress (e.g. a long hipGraphLaunch). */
struct FlagWatcher {
    std::atomic<int64_t> seen_ns{0};
    std::thread th;
    FlagWatcher(volatile uint32_t* flags, int slot, uint32_t want) {
        th = std::thread([this, flags, slot, want] {
            const auto t0 = Clock::now();
            while (__atomic_load_n(&flags[slot], __ATOMIC_ACQUIRE) != want) {
                if (Clock::now() - t0 > std::chrono::seconds(2)) return;
            }
            seen_ns.store(Clock::now().time_since_epoch().count(), std::memory_order_release);
        });
    }
    double us_after(Clock::time_point t0) {
        th.join();
        const int64_t ns = seen_ns.load(std::memory_order_acquire);
        if (ns == 0) {
            std::fprintf(stderr, "watcher: flag timeout\n");
            std::exit(1);
        }
        return static_cast<double>(ns - t0.time_since_epoch().count()) / 1e3;
    }
};

int g_iters = 200;
uint32_t g_seq = 0;

/* ---------------------------------------------------------------------------------------------------- rt */

void bench_rt(uint32_t* h, uint32_t* d, hipStream_t s, hipEvent_t ev, double pre_idle_us) {
    constexpr uint64_t kTicks = 200 * kTicksPerUs;
    Stat launch{"launch call (CPU)", {}}, to_start{"launch -> kernel start seen", {}},
        run{"kernel start -> end seen (200 us busy)", {}}, end_ev{"end seen -> hipEventQuery ready", {}},
        end_sync{"end seen -> hipStreamSynchronize return", {}}, tot_sync{"launch -> hipStreamSynchronize (no spin)", {}},
        tot_spin{"launch -> hipEventQuery spin ready", {}}, tot_flag{"launch -> end flag seen", {}};
    for (int i = 0; i < g_iters; ++i) {
        /* (a) flag-instrumented: launch, start, end, event. */
        idle_host(pre_idle_us);
        uint32_t seq = ++g_seq;
        auto t0 = Clock::now();
        hipLaunchKernelGGL(flag_busy_kernel, dim3(1), dim3(64), 0, s, d, kStart0, kEnd0, seq, kTicks);
        CHECK_HIP(hipEventRecord(ev, s));
        auto t1 = Clock::now();
        if (!spin_until(h, kStart0, seq)) { std::fprintf(stderr, "rt: start timeout\n"); std::exit(1); }
        auto t2 = Clock::now();
        if (!spin_until(h, kEnd0, seq)) { std::fprintf(stderr, "rt: end timeout\n"); std::exit(1); }
        auto t3 = Clock::now();
        while (hipEventQuery(ev) == hipErrorNotReady) {
        }
        auto t4 = Clock::now();
        launch.add(us_since(t0, t1));
        to_start.add(us_since(t0, t2));
        run.add(us_since(t2, t3));
        end_ev.add(us_since(t3, t4));
        tot_flag.add(us_since(t0, t3));
        tot_spin.add(us_since(t0, t4));

        /* (b) end flag seen -> blocking stream sync return. */
        idle_host(pre_idle_us);
        seq = ++g_seq;
        hipLaunchKernelGGL(flag_busy_kernel, dim3(1), dim3(64), 0, s, d, -1, kEnd0, seq, kTicks);
        if (!spin_until(h, kEnd0, seq)) { std::fprintf(stderr, "rt: end timeout\n"); std::exit(1); }
        auto t5 = Clock::now();
        CHECK_HIP(hipStreamSynchronize(s));
        end_sync.add(us_since(t5, Clock::now()));

        /* (c) plain launch -> blocking sync. */
        idle_host(pre_idle_us);
        seq = ++g_seq;
        auto t6 = Clock::now();
        hipLaunchKernelGGL(flag_busy_kernel, dim3(1), dim3(64), 0, s, d, -1, -1, seq, kTicks);
        CHECK_HIP(hipStreamSynchronize(s));
        tot_sync.add(us_since(t6, Clock::now()));
    }
    std::printf("  rt: 200 us kernel, host idle %.0f us before each launch\n", pre_idle_us);
    for (const Stat* st : {&launch, &to_start, &run, &tot_flag, &end_ev, &tot_spin, &end_sync, &tot_sync}) st->print();
}

/* ------------------------------------------------------------------------------------------------- graph */

void bench_graph(uint32_t* h, uint32_t* d, hipStream_t s, int n_nodes, uint64_t node_ticks) {
    hipGraph_t g = nullptr;
    hipGraphExec_t ge = nullptr;
    /* Nodes read their seq from the mapped page (kGo slot) so one instantiated graph serves every iteration. */
    CHECK_HIP(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
    for (int n = 0; n < n_nodes; ++n) {
        const int start_slot = (n == 0) ? kStart0 : -1;
        const int end_slot = (n == n_nodes - 1) ? kEnd0 : -1;
        hipLaunchKernelGGL(flag_busy_kernel, dim3(1), dim3(64), 0, s, d, start_slot, end_slot, 0u, node_ticks);
    }
    CHECK_HIP(hipStreamEndCapture(s, &g));
    CHECK_HIP(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    (void) hipGraphUpload(ge, s);
    CHECK_HIP(hipStreamSynchronize(s));

    Stat cpu{"hipGraphLaunch CPU (idle stream)", {}}, to_start{"launch -> first node start seen", {}},
        to_end{"launch -> last node end seen", {}}, cpu_busy{"hipGraphLaunch CPU (behind 5 ms kernel)", {}},
        busy_gap{"5 ms kernel end -> first node start (queued)", {}};
    for (int i = 0; i < g_iters / 4 + 5; ++i) {
        /* Graph nodes write seq 0 -> reset the slots to a known value and spin on "!= marker". */
        __atomic_store_n(&h[kStart0], 0xFFFFFFFFu, __ATOMIC_RELEASE);
        __atomic_store_n(&h[kEnd0], 0xFFFFFFFFu, __ATOMIC_RELEASE);
        FlagWatcher w_start(h, kStart0, 0u);
        FlagWatcher w_end(h, kEnd0, 0u);
        auto t0 = Clock::now();
        CHECK_HIP(hipGraphLaunch(ge, s));
        auto t1 = Clock::now();
        const double us_start = w_start.us_after(t0);
        const double us_end = w_end.us_after(t0);
        CHECK_HIP(hipStreamSynchronize(s));
        if (i >= 5) {
            cpu.add(us_since(t0, t1));
            to_start.add(us_start);
            to_end.add(us_end);
        }

        /* Pre-enqueued behind a 5 ms kernel: CPU cost of the launch and the GPU-side gap after it. */
        const uint32_t seq = ++g_seq;
        __atomic_store_n(&h[kStart0], 0xFFFFFFFFu, __ATOMIC_RELEASE);
        hipLaunchKernelGGL(flag_busy_kernel, dim3(1), dim3(64), 0, s, d, -1, kEnd1, seq, 5000 * kTicksPerUs);
        auto t4 = Clock::now();
        CHECK_HIP(hipGraphLaunch(ge, s));
        auto t5 = Clock::now();
        if (!spin_until(h, kEnd1, seq)) { std::fprintf(stderr, "graph: busy timeout\n"); std::exit(1); }
        auto t6 = Clock::now();
        while (__atomic_load_n(&h[kStart0], __ATOMIC_ACQUIRE) != 0u) {
            if (Clock::now() - t6 > std::chrono::seconds(2)) { std::fprintf(stderr, "graph: q start timeout\n"); std::exit(1); }
        }
        auto t7 = Clock::now();
        CHECK_HIP(hipStreamSynchronize(s));
        if (i >= 5) {
            cpu_busy.add(us_since(t4, t5));
            busy_gap.add(us_since(t6, t7));
        }
    }
    std::printf("  graph: %d nodes x %.0f us busy (GPU work %.2f ms)\n", n_nodes,
                static_cast<double>(node_ticks) / kTicksPerUs, n_nodes * static_cast<double>(node_ticks) / kTicksPerUs / 1e3);
    for (const Stat* st : {&cpu, &to_start, &to_end, &cpu_busy, &busy_gap}) st->print();
    CHECK_HIP(hipGraphExecDestroy(ge));
    CHECK_HIP(hipGraphDestroy(g));
}

/* -------------------------------------------------------------------------------------------------- xdev */

void bench_xdev(uint32_t* h, uint32_t* d0, uint32_t* d1, hipStream_t s0, hipStream_t s1, hipEvent_t ev0) {
    constexpr uint64_t kTicks = 300 * kTicksPerUs;
    Stat ev_gap{"GPU0 end seen -> GPU1 start (hipStreamWaitEvent)", {}},
        host_gap{"GPU0 end seen -> GPU1 start (host spin + launch)", {}},
        flag_gap{"GPU0 end seen -> GPU1 start (device flag spin)", {}},
        sync_gap{"GPU0 end seen -> GPU1 start (event sync + launch)", {}};
    for (int i = 0; i < g_iters; ++i) {
        /* (a) cross-device event wait, both pre-enqueued. */
        uint32_t seq = ++g_seq;
        CHECK_HIP(hipSetDevice(0));
        hipLaunchKernelGGL(flag_busy_kernel, dim3(1), dim3(64), 0, s0, d0, -1, kEnd0, seq, kTicks);
        CHECK_HIP(hipEventRecord(ev0, s0));
        CHECK_HIP(hipSetDevice(1));
        CHECK_HIP(hipStreamWaitEvent(s1, ev0, 0));
        hipLaunchKernelGGL(flag_busy_kernel, dim3(1), dim3(64), 0, s1, d1, kStart1, -1, seq, 0);
        if (!spin_until(h, kEnd0, seq)) { std::fprintf(stderr, "xdev: end0 timeout\n"); std::exit(1); }
        auto a = Clock::now();
        if (!spin_until(h, kStart1, seq)) { std::fprintf(stderr, "xdev: start1 timeout\n"); std::exit(1); }
        ev_gap.add(us_since(a, Clock::now()));
        CHECK_HIP(hipStreamSynchronize(s1));
        CHECK_HIP(hipSetDevice(0));
        CHECK_HIP(hipStreamSynchronize(s0));

        /* (b) host spins on GPU 0's end flag, then launches on GPU 1. */
        seq = ++g_seq;
        hipLaunchKernelGGL(flag_busy_kernel, dim3(1), dim3(64), 0, s0, d0, -1, kEnd0, seq, kTicks);
        CHECK_HIP(hipSetDevice(1));
        if (!spin_until(h, kEnd0, seq)) { std::fprintf(stderr, "xdev: end0 timeout\n"); std::exit(1); }
        auto b = Clock::now();
        hipLaunchKernelGGL(flag_busy_kernel, dim3(1), dim3(64), 0, s1, d1, kStart1, -1, seq, 0);
        if (!spin_until(h, kStart1, seq)) { std::fprintf(stderr, "xdev: start1 timeout\n"); std::exit(1); }
        host_gap.add(us_since(b, Clock::now()));
        CHECK_HIP(hipStreamSynchronize(s1));
        CHECK_HIP(hipSetDevice(0));
        CHECK_HIP(hipStreamSynchronize(s0));

        /* (c) GPU 1 pre-enqueued bounded spin on the flag GPU 0 writes at its end. */
        seq = ++g_seq;
        CHECK_HIP(hipSetDevice(1));
        hipLaunchKernelGGL(flag_wait_kernel, dim3(1), dim3(64), 0, s1, d1, kXFlag, kStart1, seq);
        CHECK_HIP(hipSetDevice(0));
        hipLaunchKernelGGL(flag_busy_kernel, dim3(1), dim3(64), 0, s0, d0, -1, kXFlag, seq, kTicks);
        if (!spin_until(h, kXFlag, seq)) { std::fprintf(stderr, "xdev: xflag timeout\n"); std::exit(1); }
        auto c = Clock::now();
        if (!spin_until(h, kStart1, seq)) { std::fprintf(stderr, "xdev: start1 timeout\n"); std::exit(1); }
        flag_gap.add(us_since(c, Clock::now()));
        CHECK_HIP(hipStreamSynchronize(s0));
        CHECK_HIP(hipSetDevice(1));
        CHECK_HIP(hipStreamSynchronize(s1));

    }
    /* (d) production style: blocking event sync on GPU 0, then launch on GPU 1 (a watcher thread timestamps
     *     GPU 0's end flag). */
    for (int i = 0; i < g_iters; ++i) {
        const uint32_t seq = ++g_seq;
        std::atomic<int64_t> end_seen_ns{0};
        std::thread watcher([&] {
            if (spin_until(h, kEnd0, seq)) {
                end_seen_ns.store(Clock::now().time_since_epoch().count(), std::memory_order_release);
            }
        });
        CHECK_HIP(hipSetDevice(0));
        hipLaunchKernelGGL(flag_busy_kernel, dim3(1), dim3(64), 0, s0, d0, -1, kEnd0, seq, kTicks);
        CHECK_HIP(hipEventRecord(ev0, s0));
        CHECK_HIP(hipEventSynchronize(ev0));
        CHECK_HIP(hipSetDevice(1));
        hipLaunchKernelGGL(flag_busy_kernel, dim3(1), dim3(64), 0, s1, d1, kStart1, -1, seq, 0);
        if (!spin_until(h, kStart1, seq)) { std::fprintf(stderr, "xdev: start1 timeout\n"); std::exit(1); }
        const auto t = Clock::now().time_since_epoch().count();
        watcher.join();
        sync_gap.add(static_cast<double>(t - end_seen_ns.load(std::memory_order_acquire)) / 1e3);
        CHECK_HIP(hipStreamSynchronize(s1));
        CHECK_HIP(hipSetDevice(0));
    }
    std::printf("  xdev: GPU 0 300 us kernel -> GPU 1 kernel start\n");
    for (const Stat* st : {&ev_gap, &host_gap, &flag_gap, &sync_gap}) st->print();
}

/* -------------------------------------------------------------------------------------------------- wait */

void bench_wait(uint32_t* h, uint32_t* d, hipStream_t s) {
    int can_wait_value = 0;
    (void) hipDeviceGetAttribute(&can_wait_value, hipDeviceAttributeCanUseStreamWaitValue, 0);
    Stat wv{"host write -> start (hipStreamWaitValue32)", {}}, wk{"host write -> start (device spin kernel)", {}},
        ln{"host launch -> start (nothing pre-enqueued)", {}};
    std::atomic<bool> stop{false};
    std::atomic<uint32_t> release_to{0};
    /* Watchdog: if a wait is still pending 100 ms after it was armed, release it. */
    std::thread watchdog([&] {
        while (!stop.load()) {
            const uint32_t want = release_to.load();
            if (want != 0 && static_cast<int32_t>(__atomic_load_n(&h[kGo], __ATOMIC_ACQUIRE) - want) < 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                if (static_cast<int32_t>(__atomic_load_n(&h[kGo], __ATOMIC_ACQUIRE) - want) < 0) {
                    std::fprintf(stderr, "wait: watchdog released seq %u\n", want);
                    __atomic_store_n(&h[kGo], want, __ATOMIC_RELEASE);
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    });
    for (int i = 0; i < g_iters; ++i) {
        if (can_wait_value != 0) {
            const uint32_t seq = ++g_seq;
            release_to.store(seq);
            hipError_t e = hipStreamWaitValue32(s, d + kGo, seq, hipStreamWaitValueGte, 0xFFFFFFFFu);
            if (e != hipSuccess) {
                std::printf("  wait: hipStreamWaitValue32 failed: %s\n", hipGetErrorString(e));
                can_wait_value = 0;
                __atomic_store_n(&h[kGo], seq, __ATOMIC_RELEASE);
            } else {
                hipLaunchKernelGGL(flag_busy_kernel, dim3(1), dim3(64), 0, s, d, kStart0, -1, seq, 0);
                idle_host(300.0); /* let the wait packet reach the CP */
                const auto a = Clock::now();
                __atomic_store_n(&h[kGo], seq, __ATOMIC_RELEASE);
                if (!spin_until(h, kStart0, seq)) { std::fprintf(stderr, "wait: wv start timeout\n"); std::exit(1); }
                wv.add(us_since(a, Clock::now()));
            }
            CHECK_HIP(hipStreamSynchronize(s));
        }
        {
            const uint32_t seq = ++g_seq;
            release_to.store(seq);
            hipLaunchKernelGGL(flag_wait_kernel, dim3(1), dim3(64), 0, s, d, kGo, kStart0, seq);
            idle_host(300.0);
            const auto a = Clock::now();
            __atomic_store_n(&h[kGo], seq, __ATOMIC_RELEASE);
            if (!spin_until(h, kStart0, seq)) { std::fprintf(stderr, "wait: wk start timeout\n"); std::exit(1); }
            wk.add(us_since(a, Clock::now()));
            CHECK_HIP(hipStreamSynchronize(s));
        }
        {
            const uint32_t seq = ++g_seq;
            idle_host(300.0);
            const auto a = Clock::now();
            hipLaunchKernelGGL(flag_busy_kernel, dim3(1), dim3(64), 0, s, d, kStart0, -1, seq, 0);
            if (!spin_until(h, kStart0, seq)) { std::fprintf(stderr, "wait: ln start timeout\n"); std::exit(1); }
            ln.add(us_since(a, Clock::now()));
            CHECK_HIP(hipStreamSynchronize(s));
        }
    }
    stop.store(true);
    watchdog.join();
    std::printf("  wait: hipDeviceAttributeCanUseStreamWaitValue = %d, device wait timeouts = %u\n", can_wait_value,
                __atomic_load_n(&h[kTimeouts], __ATOMIC_ACQUIRE));
    for (const Stat* st : {&wv, &wk, &ln}) {
        if (!st->v.empty()) st->print();
    }
}


/* ------------------------------------------------------------------------------------------------- split */

/* Order check: node i asserts counter == i, then sets i + 1 (system scope so the host can read it). */
__global__ void order_kernel(uint32_t* flags, uint32_t* counter, uint32_t i, uint32_t* bad, uint64_t ticks,
                             int start_slot) {
    if (threadIdx.x == 0) {
        if (start_slot >= 0) sys_store(flags + start_slot, 1u);
        if (*counter != i) atomicAdd(bad, 1u);
        *counter = i + 1u;
    }
    if (ticks > 0) busy(ticks);
}

struct SplitGraph {
    hipGraphExec_t head = nullptr;
    hipGraphExec_t tail = nullptr;
    uint32_t nodes = 0;
};

/* Capture the order-checked chain (memset + n_nodes kernels + a D2D copy every 50 kernels + end flag) through the
 * production FFI and split it after `head_nodes` nodes. */
SplitGraph capture_chain(hipStream_t s, uint32_t* d, uint32_t* d_counter, uint32_t* d_bad, float* d_a, float* d_b,
                         int n_nodes, uint64_t node_ticks, uint32_t head_nodes) {
    if (vegart_graph_begin_capture(s) != VEGA_OK) {
        std::fprintf(stderr, "split: begin capture failed\n");
        std::exit(1);
    }
    CHECK_HIP(hipMemsetAsync(d_counter, 0, 4, s));
    for (int n = 0; n < n_nodes; ++n) {
        hipLaunchKernelGGL(order_kernel, dim3(1), dim3(64), 0, s, d, d_counter, static_cast<uint32_t>(n), d_bad,
                           node_ticks, n == 0 ? kStart0 : -1);
        if (n % 50 == 25) CHECK_HIP(hipMemcpyAsync(d_b, d_a, 4096, hipMemcpyDeviceToDevice, s));
    }
    hipLaunchKernelGGL(flag_busy_kernel, dim3(1), dim3(64), 0, s, d, -1, kEnd0, 0u, 0);
    SplitGraph g;
    VegaGraphExecHandle head = nullptr, tail = nullptr;
    if (vegart_graph_end_capture_split(s, head_nodes, &head, &tail, &g.nodes) != VEGA_OK || head == nullptr) {
        std::fprintf(stderr, "split: end capture failed\n");
        std::exit(1);
    }
    g.head = static_cast<hipGraphExec_t>(head);
    g.tail = static_cast<hipGraphExec_t>(tail);
    return g;
}

/* Launch (head, then tail) and check every kernel node ran exactly once in captured order. */
bool run_chain(const SplitGraph& g, hipStream_t s, uint32_t* d_counter, int n_nodes) {
    CHECK_HIP(hipGraphLaunch(g.head, s));
    if (g.tail != nullptr) CHECK_HIP(hipGraphLaunch(g.tail, s));
    CHECK_HIP(hipStreamSynchronize(s));
    uint32_t counter = 0;
    CHECK_HIP(hipMemcpy(&counter, d_counter, 4, hipMemcpyDeviceToHost));
    return counter == static_cast<uint32_t>(n_nodes);
}

void destroy_chain(SplitGraph& g) {
    if (g.tail != nullptr) CHECK_HIP(hipGraphExecDestroy(g.tail));
    CHECK_HIP(hipGraphExecDestroy(g.head));
    g = SplitGraph{};
}

struct ChainBufs {
    uint32_t* counter = nullptr;
    uint32_t* bad = nullptr;
    float* a = nullptr;
    float* b = nullptr;
    ChainBufs() {
        CHECK_HIP(hipMalloc(&counter, 4));
        CHECK_HIP(hipMalloc(&bad, 4));
        CHECK_HIP(hipMalloc(&a, 4096));
        CHECK_HIP(hipMalloc(&b, 4096));
        CHECK_HIP(hipMemset(bad, 0, 4));
        CHECK_HIP(hipMemset(a, 0, 4096));
        CHECK_HIP(hipDeviceSynchronize());
    }
    ~ChainBufs() {
        (void) hipFree(b);
        (void) hipFree(a);
        (void) hipFree(bad);
        (void) hipFree(counter);
    }
    uint32_t bad_count() const {
        uint32_t v = 0;
        CHECK_HIP(hipMemcpy(&v, bad, 4, hipMemcpyDeviceToHost));
        return v;
    }
};

/* ctest: `vegart_graph_end_capture_split` keeps every node in order (split at 1 / 32 / 150 nodes), keeps graphs
 * whole for head_nodes = 0 or a chain shorter than 4 * head_nodes, and repeated launches stay correct. */
int split_check(uint32_t* d, hipStream_t s) {
    ChainBufs b;
    int failures = 0;
    struct Case {
        int n_nodes;
        uint32_t head;
        bool expect_split;
    };
    const Case cases[] = {{600, 32, true}, {600, 1, true}, {600, 150, true}, {600, 0, false}, {60, 32, false}};
    for (const Case& c : cases) {
        SplitGraph g = capture_chain(s, d, b.counter, b.bad, b.a, b.b, c.n_nodes, 0, c.head);
        const bool split = g.tail != nullptr;
        bool ok = split == c.expect_split;
        for (int rep = 0; rep < 3 && ok; ++rep) ok = run_chain(g, s, b.counter, c.n_nodes);
        ok = ok && b.bad_count() == 0u;
        std::printf("  split-check: %3d kernels (%u nodes), head %3u -> %s: %s\n", c.n_nodes, g.nodes, c.head,
                    split ? "head + tail" : "whole", ok ? "ok" : "FAIL");
        failures += ok ? 0 : 1;
        destroy_chain(g);
    }
    return failures;
}

void bench_split(uint32_t* h, uint32_t* d, hipStream_t s, int n_nodes, uint32_t head_nodes, uint64_t node_ticks) {
    ChainBufs b;
    SplitGraph full = capture_chain(s, d, b.counter, b.bad, b.a, b.b, n_nodes, node_ticks, 0);
    SplitGraph split = capture_chain(s, d, b.counter, b.bad, b.a, b.b, n_nodes, node_ticks, head_nodes);
    if (split.tail == nullptr) {
        std::printf("  split: chain split FAILED (nodes %u)\n", split.nodes);
        std::exit(1);
    }
    Stat f_cpu{"full: hipGraphLaunch CPU", {}}, f_start{"full: launch -> first node start", {}},
        f_end{"full: launch -> last node end", {}}, s_cpu{"split: head+tail hipGraphLaunch CPU", {}},
        s_start{"split: launch -> first node start", {}}, s_end{"split: launch -> last node end", {}};
    for (int i = 0; i < g_iters / 4 + 5; ++i) {
        for (int mode = 0; mode < 2; ++mode) {
            const SplitGraph& g = (mode == 0) ? full : split;
            idle_host(2000.0);
            __atomic_store_n(&h[kStart0], 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&h[kEnd0], 0xFFFFFFFFu, __ATOMIC_RELEASE);
            FlagWatcher w_start(h, kStart0, 1u);
            FlagWatcher w_end(h, kEnd0, 0u);
            const auto t0 = Clock::now();
            CHECK_HIP(hipGraphLaunch(g.head, s));
            if (g.tail != nullptr) CHECK_HIP(hipGraphLaunch(g.tail, s));
            const auto t1 = Clock::now();
            const double us_start = w_start.us_after(t0);
            const double us_end = w_end.us_after(t0);
            CHECK_HIP(hipStreamSynchronize(s));
            uint32_t counter = 0;
            CHECK_HIP(hipMemcpy(&counter, b.counter, 4, hipMemcpyDeviceToHost));
            if (counter != static_cast<uint32_t>(n_nodes)) {
                std::fprintf(stderr, "split: mode %d ran %u of %d nodes\n", mode, counter, n_nodes);
                std::exit(1);
            }
            if (i >= 5) {
                (mode == 0 ? f_cpu : s_cpu).add(us_since(t0, t1));
                (mode == 0 ? f_start : s_start).add(us_start);
                (mode == 0 ? f_end : s_end).add(us_end);
            }
        }
    }
    const uint32_t bad = b.bad_count();
    std::printf("  split: %u-node chain (%d kernels + D2D copies), head %u nodes, %.0f us busy/node, order violations %u\n",
                split.nodes, n_nodes, head_nodes, static_cast<double>(node_ticks) / kTicksPerUs, bad);
    for (const Stat* st : {&f_cpu, &f_start, &f_end, &s_cpu, &s_start, &s_end}) st->print();
    if (bad != 0) std::exit(1);
    destroy_chain(split);
    destroy_chain(full);
}

} /* namespace */

int main(int argc, char** argv) {
    std::string only;
    bool split_check_only = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--split-check") split_check_only = true;
        else if (a.rfind("--only=", 0) == 0) only = a.substr(7);
        else if (a.rfind("--iters=", 0) == 0) g_iters = std::max(8, std::atoi(a.c_str() + 8));
    }
    auto want = [&](const char* n) { return only.empty() || only.find(n) != std::string::npos; };
    int n_dev = 0;
    CHECK_HIP(hipGetDeviceCount(&n_dev));

    uint32_t* h = nullptr;
    CHECK_HIP(hipHostMalloc(reinterpret_cast<void**>(&h), 4096, hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable));
    std::memset(h, 0, 4096);
    uint32_t* d0 = nullptr;
    uint32_t* d1 = nullptr;
    CHECK_HIP(hipSetDevice(0));
    CHECK_HIP(hipHostGetDevicePointer(reinterpret_cast<void**>(&d0), h, 0));
    hipStream_t s0;
    hipEvent_t ev0;
    CHECK_HIP(hipStreamCreateWithFlags(&s0, hipStreamNonBlocking));
    CHECK_HIP(hipEventCreateWithFlags(&ev0, hipEventDisableTiming));
    hipStream_t s1 = nullptr;
    if (n_dev >= 2) {
        CHECK_HIP(hipSetDevice(1));
        CHECK_HIP(hipHostGetDevicePointer(reinterpret_cast<void**>(&d1), h, 0));
        CHECK_HIP(hipStreamCreateWithFlags(&s1, hipStreamNonBlocking));
        CHECK_HIP(hipSetDevice(0));
    }
    /* Warm up both devices. */
    for (int i = 0; i < 20; ++i) {
        hipLaunchKernelGGL(flag_busy_kernel, dim3(1), dim3(64), 0, s0, d0, -1, -1, 0u, 1000);
    }
    CHECK_HIP(hipStreamSynchronize(s0));

    if (split_check_only) {
        const int failures = split_check(d0, s0);
        CHECK_HIP(hipStreamDestroy(s0));
        if (s1 != nullptr) CHECK_HIP(hipStreamDestroy(s1));
        CHECK_HIP(hipEventDestroy(ev0));
        CHECK_HIP(hipHostFree(h));
        if (failures != 0) {
            std::fprintf(stderr, "bench_host_sync --split-check: %d failure(s)\n", failures);
            return 1;
        }
        std::printf("bench_host_sync --split-check: head + tail graphs run every node once, in captured order\n");
        return 0;
    }
    std::printf("bench_host_sync: %d devices, %d iterations\n", n_dev, g_iters);
    if (want("rt")) {
        bench_rt(h, d0, s0, ev0, 0.0);
        bench_rt(h, d0, s0, ev0, 2000.0);
    }
    if (want("graph")) {
        bench_graph(h, d0, s0, 600, 0);
        bench_graph(h, d0, s0, 600, 20 * kTicksPerUs);
    }
    if (want("xdev") && n_dev >= 2) bench_xdev(h, d0, d1, s0, s1, ev0);
    if (want("wait")) bench_wait(h, d0, s0);
    if (want("split")) {
        bench_split(h, d0, s0, 600, 48, 0);
        bench_split(h, d0, s0, 600, 16, 20 * kTicksPerUs);
        bench_split(h, d0, s0, 600, 48, 20 * kTicksPerUs);
        bench_split(h, d0, s0, 600, 96, 20 * kTicksPerUs);
    }

    CHECK_HIP(hipSetDevice(0));
    CHECK_HIP(hipDeviceSynchronize());
    if (s1 != nullptr) {
        CHECK_HIP(hipSetDevice(1));
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipStreamDestroy(s1));
        CHECK_HIP(hipSetDevice(0));
    }
    CHECK_HIP(hipEventDestroy(ev0));
    CHECK_HIP(hipStreamDestroy(s0));
    CHECK_HIP(hipHostFree(h));
    return 0;
}
