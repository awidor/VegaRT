#pragma once
#include "nemo.cuh"
#include <cstdio>
#include <cstdlib>
#include <memory>

// Diagnostic builds only. Enclose each forward in StepTrace and each traced projection
// in ProjectionTrace, calling packed() immediately after pack(). Synchronizes
// at step boundaries, so never use this build for wall-clock comparisons.
namespace nemo::trace {
#ifdef VEGART_NEMO_MX_TRACE
inline constexpr char label[] = "MX";
#else
inline constexpr char label[] = "Q8";
#endif
inline void check(hipError_t result) {
    if (result != hipSuccess) {
        std::fprintf(stderr, "Projection events: %s\n", hipGetErrorString(result));
        std::abort();
    }
}

struct Event {
    hipEvent_t handle;
    Event() { check(hipEventCreate(&handle)); }
    Event(const Event &) = delete;
    ~Event() { (void)hipEventDestroy(handle); }
    void record(Stream s) { check(hipEventRecord(handle, s)); }
    float since(const Event &other) const {
        float ms;
        check(hipEventElapsedTime(&ms, other.handle, handle));
        return ms * 1000;
    }
};

struct Sample {
    Event start, packed, done;
    int k, rows, matrices;
};

struct Events {
    Event start, done;
    Sample ops[128];
    int count = 0;
};

// A worker can submit to either stage. Keep separate device event pools.
inline thread_local Events *current = nullptr;

struct StepTrace {
    Step p;
    Stream s;
    StepTrace(Step step, Stream stream) : p(step), s(stream) {
        static thread_local std::unique_ptr<Events> stages[2];
        if (!stages[p.stage]) stages[p.stage] = std::make_unique<Events>();
        current = stages[p.stage].get();
        current->count = 0;
        current->start.record(s);
    }
    ~StepTrace() {
        auto &events = *current;
        events.done.record(s);
        check(hipEventSynchronize(events.done.handle));
        for (int i = 0; i < events.count; ++i) {
            const Sample &op = events.ops[i];
            std::fprintf(stderr, "%s_OP %u %u %u %d %d %d %.3f %.3f\n",
                         label, p.stage, p.mode, p.rows, op.k, op.rows, op.matrices,
                         op.packed.since(op.start), op.done.since(op.packed));
        }
        std::fprintf(stderr, "%s_STEP %u %u %u %d %.3f\n",
                     label, p.stage, p.mode, p.rows, events.count, events.done.since(events.start));
        current = nullptr;
    }
};

struct ProjectionTrace {
    Stream s;
    Sample *op = nullptr;
    ProjectionTrace(Stream stream, int k, int rows, int matrices) : s(stream) {
        if (!current) return;
        if (current->count >= 128) std::abort();
        op = &current->ops[current->count++];
        op->k = k;
        op->rows = rows;
        op->matrices = matrices;
        op->start.record(s);
    }
    void packed() { if (op) op->packed.record(s); }
    ~ProjectionTrace() { if (op) op->done.record(s); }
};
} // namespace nemo::trace
