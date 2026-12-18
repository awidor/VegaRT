// Standalone cooperative-vs-direct comparison of Nano's two-step MTP
// vocabulary reduction. Never substitutes a kernel in the serving path.
#include "nemo_projection.cuh"
#include <hip/hip_cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
using namespace nemo;

void check(hipError_t code) {
    if (code != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(code));
        std::exit(1);
    }
}

__global__ void cooperative_propose(const float *logits, ProposalKey *groups, Row *meta, unsigned *out) {
    unsigned row = blockIdx.y, lane = threadIdx.x;
    ProposalKey key = 0;
    for (unsigned token = blockIdx.x * 64 + lane; token < VOCAB; token += gridDim.x * 64) {
        float x = logits[row * VOCAB + token];
        ProposalKey value = isfinite(x) ? (ProposalKey(ordered(x)) << 32) | ~token : ~0ull;
        key = max(key, value);
    }
    key = best_key(key);
    if (!lane) groups[row * gridDim.x + blockIdx.x] = key;
    cooperative_groups::this_grid().sync();
    if (blockIdx.x != 0) return;
    key = 0;
    for (unsigned i = lane; i < gridDim.x; i += 64)
        key = max(key, groups[row * gridDim.x + i]);
    key = best_key(key);
    if (!lane) {
        if (key == ~0ull) {
            out[row] = UINT32_MAX;
        } else {
            out[row] = meta[row].token = ~unsigned(key);
            ++meta[row].pos;
        }
    }
}

template<class T> struct Buffer {
    T *ptr = nullptr;
    explicit Buffer(size_t count) { check(hipMalloc(&ptr, count * sizeof(T))); }
    ~Buffer() { (void)hipFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

void compare(int device, int rows, int limit) {
    // All blocks in a cooperative grid must be resident together.
    int blocks = std::min(PROPOSAL_GROUPS, limit / rows);
    if (blocks < 1) {
        std::printf("SKIP cooperative gpu=%d rows=%d limit=%d\n", device, rows, limit);
        return;
    }
    Buffer<float> logits(rows * VOCAB);
    Buffer<ProposalKey> groups(rows * PROPOSAL_GROUPS);
    Buffer<Row> meta(rows);
    Buffer<unsigned> ids(rows);
    std::vector<float> input(rows * VOCAB);
    for (int i = 0; i < rows * VOCAB; ++i) input[i] = float(i % 503) / 1024.f;
    for (int i = 0; i < rows; ++i) {
        float *p = input.data() + i * VOCAB;
        p[7 + i] = p[VOCAB - 1 - i] = 2.f;
    }
    hipEvent_t start, end;
    check(hipEventCreate(&start));
    check(hipEventCreate(&end));
    void *args[] = {&logits.ptr, &groups.ptr, &meta.ptr, &ids.ptr};
    auto launch = [&](bool coop) {
        if (coop) {
            check(hipLaunchCooperativeKernel(reinterpret_cast<const void*>(cooperative_propose),
                                              dim3(blocks, rows), dim3(64), args, 0, nullptr));
        } else {
            proposal_groups<<<dim3(PROPOSAL_GROUPS, rows), 64>>>(logits.ptr, groups.ptr);
            advance_draft<<<rows, 64>>>(meta.ptr, groups.ptr, ids.ptr);
            check(hipGetLastError());
        }
    };
    auto verify = [&]() {
        check(hipMemcpy(logits.ptr, input.data(), input.size() * sizeof(float), hipMemcpyHostToDevice));
        std::vector<unsigned> reference(rows), output(rows);
        std::vector<Row> refmeta(rows), current(rows);
        for (bool coop : {false, true}) {
            check(hipMemset(meta.ptr, 0, rows * sizeof(Row)));
            check(hipMemset(ids.ptr, coop ? 1 : 0, rows * sizeof(unsigned)));
            launch(coop);
            check(hipMemcpy((coop ? output : reference).data(), ids.ptr,
                            rows * sizeof(unsigned), hipMemcpyDeviceToHost));
            check(hipMemcpy((coop ? current : refmeta).data(), meta.ptr,
                            rows * sizeof(Row), hipMemcpyDeviceToHost));
        }
        if (output != reference || std::memcmp(current.data(), refmeta.data(), rows * sizeof(Row))) {
            std::fprintf(stderr, "cooperative token/position mismatch\n");
            std::exit(1);
        }
    };
    verify();
    for (int round = 0; round < 4; ++round) {
        bool coop = round == 1 || round == 2;
        for (int i = 0; i < 10; ++i) launch(coop);
        check(hipEventRecord(start));
        for (int i = 0; i < 100; ++i) launch(coop);
        check(hipEventRecord(end));
        check(hipEventSynchronize(end));
        float ms = 0;
        check(hipEventElapsedTime(&ms, start, end));
        std::printf("MTP gpu=%d rows=%d limit=%d grid=%d coop=%d us=%.3f\n",
                    device, rows, limit, blocks * rows, int(coop), ms * 10.f);
    }
    input.back() = NAN;
    verify();
    check(hipEventDestroy(end));
    check(hipEventDestroy(start));
}
} // namespace

int main() {
    int count = 0;
    check(hipGetDeviceCount(&count));
    if (count != 2) return 1;
    for (int device = 0; device < count; ++device) {
        check(hipSetDevice(device));
        int available = 0, per_cu = 0, cus = 0;
        check(hipDeviceGetAttribute(&available, hipDeviceAttributeCooperativeLaunch, device));
        if (!available) {
            std::printf("SKIP cooperative gpu=%d unsupported\n", device);
            continue;
        }
        check(hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, device));
        check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu, cooperative_propose, 64, 0));
        if (per_cu < 1 || cus < 1) return 1;
        for (int rows : {1, 2, 3}) compare(device, rows, per_cu * cus);
    }
}
