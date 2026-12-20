cmake_minimum_required(VERSION 3.24)
project(vegart_kernels LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)

# Strictly target AMD MI50 (gfx906 / Vega 20, native wave64, SRAMECC on, XNACK off).
set(VEGART_GFX906_ARCH "gfx906:sramecc+:xnack-" CACHE STRING "Pinned gfx906 offload target")
set(CMAKE_HIP_ARCHITECTURES "${VEGART_GFX906_ARCH}" CACHE STRING "HIP architecture" FORCE)

# Support both /opt/rocm (ROCm 6.4/7.x) and Debian system ROCm (/usr/lib/x86_64-linux-gnu/cmake).
list(APPEND CMAKE_PREFIX_PATH "/opt/rocm" "/usr/lib/x86_64-linux-gnu/cmake")

# Parity gate (AGENTS.md): NEVER enable fast-math!
option(VEGART_BUILD_TESTS "Build standalone C++/HIP kernel parity tests" ON)
option(VEGART_ENABLE_ROCBLAS "Link rocBLAS for prefill FP16 dense GEMMs" ON)

find_package(hip REQUIRED)
if(VEGART_ENABLE_ROCBLAS)
    find_package(rocblas REQUIRED)
endif()

set(VEGART_KERNEL_HIP_SOURCES
    src/elementwise.cu
    src/quantize_act.cu
    src/rope.cu
    src/ple.cu
    src/mmvq.cu
    src/mmq_prefill.cu
    src/moe_decode.cu
    src/moe_prefill.cu
    src/router.cu
    src/hc.cu
    src/qsa.cu
    src/gdn.cu
    src/dflash2.cu
    src/gemm_rocblas.cu
    src/sample.cu
    src/stage_forward.cu
    src/vision.cu
    src/nemo.cu
    src/nemo_vision.cu
)

set(VEGART_KERNEL_CXX_SOURCES
    src/hip_graph_ffi.cpp
)

set_source_files_properties(${VEGART_KERNEL_HIP_SOURCES} PROPERTIES LANGUAGE HIP)
option(VEGART_NEMO_Q8_TRACE "Synchronizing Nano Q8 diagnostics for isolated direct launches" OFF)
option(VEGART_NEMO_MX_TRACE "Synchronizing Nano MXFP4 diagnostics for isolated direct launches" OFF)
if(VEGART_NEMO_MX_TRACE AND VEGART_NEMO_Q8_TRACE)
    message(FATAL_ERROR "Select a single projection trace")
endif()
if(VEGART_NEMO_MX_TRACE)
    set_property(SOURCE src/nemo.cu APPEND PROPERTY COMPILE_DEFINITIONS VEGART_NEMO_MX_TRACE)
endif()
if(VEGART_NEMO_Q8_TRACE)
    set_property(SOURCE src/nemo.cu APPEND PROPERTY COMPILE_DEFINITIONS VEGART_NEMO_Q8_TRACE)
endif()

add_library(vegart_kernels STATIC
    ${VEGART_KERNEL_CXX_SOURCES}
    ${VEGART_KERNEL_HIP_SOURCES}
)

target_include_directories(vegart_kernels
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_definitions(vegart_kernels
    PUBLIC
        VEGART_GFX906=1
        $<$<BOOL:${VEGART_ENABLE_ROCBLAS}>:VEGART_HAS_ROCBLAS=1>
)

target_compile_options(vegart_kernels
    PRIVATE
        $<$<COMPILE_LANGUAGE:HIP>:
            --offload-arch=${VEGART_GFX906_ARCH}
            -O3
            -fno-fast-math
            -mwavefrontsize64
            -Wall
            -Wextra
            -Wno-unused-parameter
        >
        $<$<COMPILE_LANGUAGE:CXX>:
            -O3
            -fno-fast-math
            -Wall
            -Wextra
            -Wno-unused-parameter
        >
)

# Mandatory per parity gate: disable FP contraction on activation quantization & elementwise glue
# so Q8_K magic-bias rounding and non-contracted FP32 ops match scalar references bit-for-bit.
set_source_files_properties(
    src/quantize_act.cu
    src/elementwise.cu
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off"
)

target_link_libraries(vegart_kernels
    PUBLIC
        hip::host
        $<$<BOOL:${VEGART_ENABLE_ROCBLAS}>:roc::rocblas>
)

set_target_properties(vegart_kernels PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    POSITION_INDEPENDENT_CODE ON
)

# Automated 0 B Scratch Spill & VGPR Occupancy Audit Target (AGENTS.md mandatory gate)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_custom_target(audit_zero_spill
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/scripts/audit_zero_spill.py
            $<TARGET_FILE:vegart_kernels>
    DEPENDS vegart_kernels
    COMMENT "Auditing libvegart_kernels.a for 0 B gfx906 scratch spill and VGPR occupancy"
    VERBATIM
)

# Standalone C++/HIP Kernel Parity Tests (bitwise / rel_l2 < 1e-3 against FP64 scalar reference)
if(VEGART_BUILD_TESTS)
    enable_testing()

    set(VEGART_PARITY_TESTS
        test_quant_cow_parity
        test_mmvq_router_hc_parity
        test_moe_qsa_gdn_sample_parity
        test_vision_parity
        test_nemo_parity
    )

    foreach(tname IN LISTS VEGART_PARITY_TESTS)
        set(tsrc "${CMAKE_CURRENT_SOURCE_DIR}/tests/${tname}.cu")
        set_source_files_properties(${tsrc} PROPERTIES LANGUAGE HIP)
        add_executable(${tname} ${tsrc})
        target_link_libraries(${tname} PRIVATE vegart_kernels hip::host)
        target_compile_options(${tname} PRIVATE
            $<$<COMPILE_LANGUAGE:HIP>:--offload-arch=${VEGART_GFX906_ARCH} -O3 -fno-fast-math>
        )
        add_test(NAME ${tname} COMMAND ${tname})
    endforeach()

    # Routed-MoE prefill / decode microbenchmarks; their --parity-only modes are bitwise parity tests
    # (prefill schedules vs each other, decode Lever 2A fast kernels vs the legacy kernels).
    foreach(bname IN ITEMS bench_nemo_cooperative bench_nemo_hardware bench_nemo_prefill bench_nemo_q8 bench_nemo_lds bench_nemo_decode bench_nemo_mx bench_nemo_vision bench_moe_prefill bench_moe_decode bench_decode_micro bench_mmvq_decode bench_mmq_prefill
                          bench_host_sync bench_qsa_prefill)
        set(moe_bench_src "${CMAKE_CURRENT_SOURCE_DIR}/tests/${bname}.cu")
        set_source_files_properties(${moe_bench_src} PROPERTIES LANGUAGE HIP)
        add_executable(${bname} ${moe_bench_src})
        target_link_libraries(${bname} PRIVATE vegart_kernels hip::host)
        target_compile_options(${bname} PRIVATE
            $<$<COMPILE_LANGUAGE:HIP>:--offload-arch=${VEGART_GFX906_ARCH} -O3 -fno-fast-math>
        )
    endforeach()
    # Build the larger experimental sweep only on explicit request.
    set_target_properties(bench_nemo_q8 bench_nemo_lds bench_nemo_decode bench_nemo_mx bench_nemo_vision PROPERTIES EXCLUDE_FROM_ALL TRUE)
    add_test(NAME test_moe_prefill_schedule_parity COMMAND bench_moe_prefill --parity-only)
    add_test(NAME test_moe_decode_fast_parity COMMAND bench_moe_decode --parity-only)
    # M9 decode micro-kernels (router / GDN alpha-beta + recurrence / DFlash2 conv2 / planar Q6_K) vs legacy, 0 bit diffs.
    add_test(NAME test_m9_decode_micro_parity COMMAND bench_decode_micro --parity-only)
    # M10 dense decode MMVQ (multi-matrix qkv+z / q+k+v, fused shexp gate+up+SwiGLU+Q8_1, shexp down+combine,
    # SoA Q8_0) vs the legacy launches they replace, 0 bit diffs.
    add_test(NAME test_m10_mmvq_parity COMMAND bench_mmvq_decode --parity-only)
    # M11 dense prefill MMQ (SoA Q8_0, planar/AoS Q6_K, Q5_K, Q4_K, IQ4_XS) vs decode mmvq (rel_l2 < 1e-6) and an
    # FP64 reference, bitwise batch invariance across N / token offset / tile shape; split-4 HC_down vs single GEMM.
    add_test(NAME test_mmq_prefill_parity COMMAND bench_mmq_prefill --parity-only)
    # M13 head + tail stage graphs (`vegart_graph_end_capture_split`): every captured node runs once, in order.
    add_test(NAME test_graph_split_order COMMAND bench_host_sync --split-check)
    # M14 `qsa_attn_prefill12_v3` SGPR-Q + K-prefetch kernel vs the M13 LDS-Q kernel: 0 bit diffs (top-K + causal).
    add_test(NAME test_qsa_prefill_v3_ab COMMAND bench_qsa_prefill --parity-only)
    # M16 coalesced multi-prompt prefill: every member's rows of a packed sweep (per-segment rocBLAS GEMMs incl. split-4
    # HC down, MMQ, routed MoE small / tiled paths, class-following decisions) bitwise == that member's solo sweep.
    set(cbi_src "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_coalesced_batch_invariance.cu")
    set_source_files_properties(${cbi_src} PROPERTIES LANGUAGE HIP)
    add_executable(test_coalesced_batch_invariance ${cbi_src})
    target_link_libraries(test_coalesced_batch_invariance PRIVATE vegart_kernels hip::host)
    target_compile_options(test_coalesced_batch_invariance PRIVATE
        $<$<COMPILE_LANGUAGE:HIP>:--offload-arch=${VEGART_GFX906_ARCH} -O3 -fno-fast-math>
    )
    add_test(NAME test_coalesced_batch_invariance COMMAND test_coalesced_batch_invariance)

    # Standalone gfx906 rocBLAS Tensile autotuner (explicitly NOT registered with ctest).
    if(VEGART_ENABLE_ROCBLAS)
        set(tuner_src "${CMAKE_CURRENT_SOURCE_DIR}/tests/tune_rocblas_gfx906.cu")
        set_source_files_properties(${tuner_src} PROPERTIES LANGUAGE HIP)
        add_executable(tune_rocblas_gfx906 ${tuner_src})
        target_link_libraries(tune_rocblas_gfx906 PRIVATE vegart_kernels hip::host roc::rocblas)
        target_compile_options(tune_rocblas_gfx906 PRIVATE
            $<$<COMPILE_LANGUAGE:HIP>:--offload-arch=${VEGART_GFX906_ARCH} -O3 -fno-fast-math>
        )
    endif()
endif()
