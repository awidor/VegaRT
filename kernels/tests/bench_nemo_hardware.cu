// Local hardware inventory. No kernels are launched by the default command.
#include "vegart_ffi.h"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>

static int attribute(int gpu, hipDeviceAttribute_t id) {
    int value = -1;
    return hipDeviceGetAttribute(&value, id, gpu) == hipSuccess ? value : -1;
}

int main(int argc, char **argv) {
    if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "--mask") != 0)) {
        std::fprintf(stderr, "usage: bench_nemo_hardware [--mask]\n");
        return 2;
    }
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count != 2) {
        std::fprintf(stderr, "expected two visible GPUs\n");
        return 1;
    }
    for (int gpu = 0; gpu < count; ++gpu) {
        int peer = -1;
        if (hipDeviceCanAccessPeer(&peer, gpu, 1 - gpu) != hipSuccess) peer = -1;
        char pci[32] = {};
        if (hipDeviceGetPCIBusId(pci, sizeof(pci), gpu) != hipSuccess) pci[0] = 0;
        int mask = -1;
        if (argc == 2) {
            VegaStreamHandle stream = nullptr;
            mask = vegart_nemo_masked_stream(gpu, 48, &stream) == VEGA_OK ? 1 : 0;
            if (stream) vegart_stream_destroy(stream);
        }
        std::printf("{\"gpu\":%d,\"pci\":\"%s\",\"cus\":%d,\"concurrent\":%d,"
                    "\"cooperative\":%d,\"map_host\":%d,\"peer\":%d,\"mask48\":%d}\n",
                    gpu, pci, attribute(gpu, hipDeviceAttributeMultiprocessorCount),
                    attribute(gpu, hipDeviceAttributeConcurrentKernels),
                    attribute(gpu, hipDeviceAttributeCooperativeLaunch),
                    attribute(gpu, hipDeviceAttributeCanMapHostMemory), peer, mask);
    }
}
