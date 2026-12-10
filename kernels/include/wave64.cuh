/*
 * VegaRT Pure gfx906 (Vega 20 / MI50) Native Wave64 Primitives Header.
 *
 * Strictly HIP C++20 for AMD gfx906 (64-lane wavefronts, 60 CUs, 64 KiB LDS/CU):
 *   - Zero CUDA/Volta/SM60/RDNA/CDNA branches.
 *   - Zero fast-math; explicit non-contracted FP32 ops (`#pragma clang fp contract(off)`).
 *   - Hardware `v_dot4_i32_i8` (`__builtin_amdgcn_sdot4`), `v_dot2_f32_f16` (`__builtin_amdgcn_fdot2`),
 *     and `v_perm_b32` (`__builtin_amdgcn_perm`, eliminating HIP's scratch-spilling `__byte_perm`).
 *   - Exact IEEE-754 FP16 / BF16 bit-level converters matching scalar references bit-for-bit.
 */
#pragma once

#ifndef HIP_DISABLE_WARP_SYNC_BUILTINS
#define HIP_DISABLE_WARP_SYNC_BUILTINS 1
#endif

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "vegart_ffi.h"

namespace vegart {

constexpr int kWaveSize = 64;

inline VegaStatus status_from_hip(hipError_t err) noexcept {
    if (err == hipSuccess) return VEGA_OK;
    if (err == hipErrorOutOfMemory) return VEGA_ERR_OUT_OF_MEMORY;
    if (err == hipErrorInvalidValue || err == hipErrorInvalidDevice) return VEGA_ERR_INVALID_ARG;
    if (err == hipErrorNotReady) return VEGA_ERR_NOT_READY;
    if (err == hipErrorNotSupported) return VEGA_ERR_UNSUPPORTED;
    return VEGA_ERR_HIP_RUNTIME;
}

/* GCN/gfx906 LDS opt-in attribute fallback: some HIP runtimes report 0 for Optin on Vega 20. */
inline hipError_t device_max_shared_mem(int dev, int* out_bytes) noexcept {
    int v = 0;
    hipError_t e = hipDeviceGetAttribute(&v, hipDeviceAttributeSharedMemPerBlockOptin, dev);
    if (e != hipSuccess || v <= 0) {
        (void) hipGetLastError();
        e = hipDeviceGetAttribute(&v, hipDeviceAttributeMaxSharedMemoryPerBlock, dev);
    }
    if (e == hipSuccess && out_bytes != nullptr) {
        *out_bytes = v;
    }
    return e;
}

/* Exact IEEE-754 round-to-nearest-even f32 -> fp16 bits (single-cycle v_cvt_f16_f32 on gfx906 GPU!).
 * Inline asm prevents LLVM-17's AMDGPU `v_fma_mixlo_f16(a, b, +0.0)` fold that loses `-0.0` sign bit. */
__host__ __device__ __forceinline__ uint16_t f16_from_f32(float f) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t h = 0u;
    asm("v_cvt_f16_f32 %0, %1" : "=v"(h) : "v"(f));
    return static_cast<uint16_t>(h);
#else
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t rawexp = (x >> 23) & 0xFFu;
    const int exp = static_cast<int>(rawexp) - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    if (rawexp == 0xFFu) return static_cast<uint16_t>(sign | 0x7C00u | (man ? 0x200u : 0u));
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        man |= 0x800000u;
        const uint32_t sh = static_cast<uint32_t>(14 - exp);
        uint32_t h = (man >> sh) & 0x3FFu;
        const uint32_t rem = man & ((1u << sh) - 1u);
        if (rem > (1u << (sh - 1)) || (rem == (1u << (sh - 1)) && (h & 1u))) ++h;
        return static_cast<uint16_t>(sign | h);
    }
    uint16_t h = static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (man >> 13));
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return h;
#endif
}

/* Exact fp16 bits -> f32 (single-cycle hardware v_cvt_f32_f16 on gfx906 GPU, preserves all subnormals!). */
__host__ __device__ __forceinline__ float f32_from_f16(uint16_t h) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<float>(__builtin_bit_cast(_Float16, h));
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t ex = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x3FFu;
    uint32_t out = 0;
    if (ex == 0) {
        if (man == 0) {
            out = sign;
        } else {
            uint32_t m = man;
            int s = 0;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                ++s;
            }
            out = sign | (static_cast<uint32_t>(113 - s) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (ex == 31) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((ex - 15 + 127) << 23) | (man << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
#endif
}

/* Round-to-nearest-even f32 -> bf16 bits (passes NaN through as quiet NaN). */
__host__ __device__ __forceinline__ uint16_t bf16_from_f32(float f) noexcept {
    uint32_t i = 0;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&i, &f, 4);
#else
    std::memcpy(&i, &f, 4);
#endif
    if ((i & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((i >> 16) | 64u);
    i = (i + ((i >> 16) & 1u) + 0x7FFFu) & 0xFFFF0000u;
    return static_cast<uint16_t>(i >> 16);
}

/* Exact bf16 bits -> f32. */
__host__ __device__ __forceinline__ float f32_from_bf16(uint16_t h) noexcept {
    const uint32_t i = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&f, &i, 4);
#else
    std::memcpy(&f, &i, 4);
#endif
    return f;
}

#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__)

using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));
using i8x4_t = int8_t __attribute__((ext_vector_type(4)));
using u8x4_t = uint8_t __attribute__((ext_vector_type(4)));

/* Native gfx906 signed int8x4 dot-accumulate (`v_dot4_i32_i8`). */
__device__ __forceinline__ int vega_sdot4(int a, int b, int c) noexcept {
#if defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    const int8_t* va = reinterpret_cast<const int8_t*>(&a);
    const int8_t* vb = reinterpret_cast<const int8_t*>(&b);
    return c + va[0] * vb[0] + va[1] * vb[1] + va[2] * vb[2] + va[3] * vb[3];
#endif
}

/* Native gfx906 FP16x2 dot-accumulate into FP32 (`v_dot2_f32_f16`). */
__device__ __forceinline__ float vega_fdot2(f16x2_t a, f16x2_t b, float c) noexcept {
#if defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__)
    return __builtin_amdgcn_fdot2(a, b, c, false);
#else
    return fmaf(static_cast<float>(a[0]), static_cast<float>(b[0]),
                fmaf(static_cast<float>(a[1]), static_cast<float>(b[1]), c));
#endif
}

__device__ __forceinline__ f16x2_t vega_pack_f16x2(float a, float b) noexcept {
    return f16x2_t{static_cast<_Float16>(a), static_cast<_Float16>(b)};
}

__device__ __forceinline__ f16x2_t vega_pack_f16x2_sat(float a, float b) noexcept {
    return f16x2_t{
        static_cast<_Float16>(fminf(fmaxf(a, -65504.0f), 65504.0f)),
        static_cast<_Float16>(fminf(fmaxf(b, -65504.0f), 65504.0f))
    };
}

/* Native single-instruction `v_perm_b32` byte permute (avoids HIP's scratch-spilling __byte_perm!). */
__device__ __forceinline__ uint32_t vega_byte_perm(uint32_t x, uint32_t y, uint32_t sel_nibbles) noexcept {
    const uint32_t sel = (sel_nibbles & 0x7u)
                       | ((sel_nibbles & 0x70u) << 4)
                       | ((sel_nibbles & 0x700u) << 8)
                       | ((sel_nibbles & 0x7000u) << 12);
    return __builtin_amdgcn_perm(y, x, sel);
}

/* Four-byte SIMD wrapping subtract / compare without scratch spills. */
__device__ __forceinline__ int vega_vsub4(int a, int b) noexcept {
    const u8x4_t va = __builtin_bit_cast(u8x4_t, static_cast<uint32_t>(a));
    const u8x4_t vb = __builtin_bit_cast(u8x4_t, static_cast<uint32_t>(b));
    return static_cast<int>(__builtin_bit_cast(uint32_t, static_cast<u8x4_t>(va - vb)));
}

/* Subtract 32 from each byte of a 6-bit unsigned packed word (Q6_K fast path on gfx906). */
__device__ __forceinline__ int vega_sub32_bytes(int v) noexcept {
    return vega_vsub4(v, 0x20202020);
}

/* Strict non-contracted FP32 arithmetic matching scalar/GGML rounding bit-for-bit. */
__device__ __forceinline__ float vega_fmul_rn(float a, float b) noexcept {
#pragma clang fp contract(off)
    return a * b;
}

__device__ __forceinline__ float vega_fadd_rn(float a, float b) noexcept {
#pragma clang fp contract(off)
    return a + b;
}

__device__ __forceinline__ float vega_fsub_rn(float a, float b) noexcept {
#pragma clang fp contract(off)
    return a - b;
}

/* Zero-VGPR gfx906 32-lane bitmode ds_swizzle_b32 (eliminates ds_bpermute address VGPRs!). */
template <int pattern>
__device__ __forceinline__ int vega_ds_swizzle_i32(int v) noexcept {
    return __builtin_amdgcn_ds_swizzle(v, pattern);
}

template <int pattern>
__device__ __forceinline__ uint32_t vega_ds_swizzle_u32(uint32_t v) noexcept {
    return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(v), pattern));
}

template <int pattern>
__device__ __forceinline__ float vega_ds_swizzle_f32(float v) noexcept {
    const int i = __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), pattern);
    return __builtin_bit_cast(float, i);
}

/* Wave64 reductions (full 64-lane wavefront: 1x bpermute for xor-32, 5x zero-VGPR ds_swizzle for 16..1). */
__device__ __forceinline__ float wave64_sum(float v) noexcept {
    v += __shfl_xor(v, 32, 64);
    v += vega_ds_swizzle_f32<0x401F>(v);
    v += vega_ds_swizzle_f32<0x201F>(v);
    v += vega_ds_swizzle_f32<0x101F>(v);
    v += vega_ds_swizzle_f32<0x081F>(v);
    v += vega_ds_swizzle_f32<0x041F>(v);
    return v;
}

__device__ __forceinline__ double wave64_sum_f64(double v) noexcept {
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 64);
    }
    return v;
}

__device__ __forceinline__ float wave64_max(float v) noexcept {
    v = fmaxf(v, __shfl_xor(v, 32, 64));
    v = fmaxf(v, vega_ds_swizzle_f32<0x401F>(v));
    v = fmaxf(v, vega_ds_swizzle_f32<0x201F>(v));
    v = fmaxf(v, vega_ds_swizzle_f32<0x101F>(v));
    v = fmaxf(v, vega_ds_swizzle_f32<0x081F>(v));
    v = fmaxf(v, vega_ds_swizzle_f32<0x041F>(v));
    return v;
}

/* Logical 32-lane sub-wave reductions (zero address VGPRs via ds_swizzle_b32, 0 ULP exact!). */
__device__ __forceinline__ float subwave32_sum(float v) noexcept {
    v += vega_ds_swizzle_f32<0x401F>(v);
    v += vega_ds_swizzle_f32<0x201F>(v);
    v += vega_ds_swizzle_f32<0x101F>(v);
    v += vega_ds_swizzle_f32<0x081F>(v);
    v += vega_ds_swizzle_f32<0x041F>(v);
    return v;
}

__device__ __forceinline__ float subwave32_max(float v) noexcept {
    v = fmaxf(v, vega_ds_swizzle_f32<0x401F>(v));
    v = fmaxf(v, vega_ds_swizzle_f32<0x201F>(v));
    v = fmaxf(v, vega_ds_swizzle_f32<0x101F>(v));
    v = fmaxf(v, vega_ds_swizzle_f32<0x081F>(v));
    v = fmaxf(v, vega_ds_swizzle_f32<0x041F>(v));
    return v;
}

__device__ __forceinline__ uint32_t subwave32_ballot(int pred) noexcept {
    const unsigned long long b = __ballot(pred);
    return static_cast<uint32_t>(b >> (__lane_id() & 32u));
}

__device__ __forceinline__ void wave_fence() noexcept {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

/* Native gfx906 16-entry int8 codebook lookup using 6x v_perm_b32 (zero scratch spills). */
__device__ __forceinline__ int2 iq4_table_lookup_gfx906(int q4, const int8_t* table) noexcept {
    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(table);
    const uint32_t q_even = static_cast<uint32_t>(q4);
    const uint32_t q_odd = static_cast<uint32_t>(q4) >> 4;
    const uint32_t el = __builtin_amdgcn_perm(v32[1], v32[0], q_even & 0x07070707u);
    const uint32_t ol = __builtin_amdgcn_perm(v32[1], v32[0], q_odd & 0x07070707u);
    const uint32_t eh = __builtin_amdgcn_perm(v32[3], v32[2], q_even & 0x07070707u);
    const uint32_t oh = __builtin_amdgcn_perm(v32[3], v32[2], q_odd & 0x07070707u);
    return make_int2(
        static_cast<int>(__builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_even & 0x08080808u) >> 1))),
        static_cast<int>(__builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_odd & 0x08080808u) >> 1)))
    );
}

/* Compile-time immediate SGPR IQ4_NL codebook lookup (zero memory reads, 0 ULP exact to kvalues_iq4nl!). */
__device__ __forceinline__ int2 iq4_table_lookup_iq4nl_gfx906(int q4) noexcept {
    constexpr uint32_t v0 = 0xBFAD9881u; /* -127, -104, -83, -65 */
    constexpr uint32_t v1 = 0xF6EADDCFu; /*  -49,  -35, -22, -10 */
    constexpr uint32_t v2 = 0x26190D01u; /*    1,   13,  25,  38 */
    constexpr uint32_t v3 = 0x71594535u; /*   53,   69,  89, 113 */
    const uint32_t q_even = static_cast<uint32_t>(q4);
    const uint32_t q_odd = static_cast<uint32_t>(q4) >> 4;
    const uint32_t el = __builtin_amdgcn_perm(v1, v0, q_even & 0x07070707u);
    const uint32_t ol = __builtin_amdgcn_perm(v1, v0, q_odd & 0x07070707u);
    const uint32_t eh = __builtin_amdgcn_perm(v3, v2, q_even & 0x07070707u);
    const uint32_t oh = __builtin_amdgcn_perm(v3, v2, q_odd & 0x07070707u);
    return make_int2(
        static_cast<int>(__builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_even & 0x08080808u) >> 1))),
        static_cast<int>(__builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_odd & 0x08080808u) >> 1)))
    );
}

/* Apply 4-bit sign nibble to 4 packed non-zero grid bytes: (g ^ mask) + ones (zero borrow across bytes).
 * Uses single-cycle `v_mul_u32_u24` + `v_perm_b32` (6 full-rate ALU ops vs 14 + 4 VCC stalls, bitwise exact!). */
__device__ __forceinline__ int apply_nib_sign(int grid_word, uint32_t sign_nib) noexcept {
    const uint32_t s = sign_nib & 0xFu;
#ifdef __HIP_DEVICE_COMPILE__
    const uint32_t sel = __umul24(s, 0x00810204u) & 0x04040404u;
    const uint32_t mask = __builtin_amdgcn_perm(0xFFFFFFFFu, 0x00000000u, sel);
    return static_cast<int>((static_cast<uint32_t>(grid_word) ^ mask) + (sel >> 2));
#else
    const uint32_t b0 = (s & 1u) ? 0x000000FFu : 0u;
    const uint32_t b1 = (s & 2u) ? 0x0000FF00u : 0u;
    const uint32_t b2 = (s & 4u) ? 0x00FF0000u : 0u;
    const uint32_t b3 = (s & 8u) ? 0xFF000000u : 0u;
    const uint32_t mask = b0 | b1 | b2 | b3;
    const uint32_t ones = mask & 0x01010101u;
    return static_cast<int>((static_cast<uint32_t>(grid_word) ^ mask) + ones);
#endif
}

/*
 * Native gfx906 unaligned 16/32/64/128-bit GLOBAL VMEM loads (safe for 18B IQ4_NL/Q2_0, 110B IQ3_S, 210B Q6_K).
 * Using `address_space(1)` + `aligned(4)` vector types emits pure `global_load_{ushort,dword,dwordx2,dwordx4}`
 * even when pointers originate from GPU-resident `uint64_t` tables (e.g. MoE `grp_ptr[g]`), eliminating
 * `flat_load` `lgkmcnt` pollution so software-pipelined VMEM prefetches overlap cleanly with LDS reads!
 * Callers MUST pass global memory pointers.
 */
#ifdef __HIP_DEVICE_COMPILE__
using vega_v2i32_a4 = int __attribute__((ext_vector_type(2), aligned(4)));
using vega_v4i32_a4 = int __attribute__((ext_vector_type(4), aligned(4)));
#endif

__device__ __forceinline__ uint16_t load_u16_b2(const void* x) noexcept {
#ifdef __HIP_DEVICE_COMPILE__
    return *reinterpret_cast<const uint16_t __attribute__((address_space(1)))*>(reinterpret_cast<uintptr_t>(x));
#else
    uint16_t v;
    __builtin_memcpy(&v, x, sizeof(v));
    return v;
#endif
}

__device__ __forceinline__ int load_int_b2(const void* x, int i32) noexcept {
#ifdef __HIP_DEVICE_COMPILE__
    const uintptr_t addr = reinterpret_cast<uintptr_t>(x) + static_cast<size_t>(i32) * 4u;
    return *reinterpret_cast<const int __attribute__((address_space(1)))*>(addr);
#else
    const uint8_t* p = reinterpret_cast<const uint8_t*>(x) + static_cast<size_t>(i32) * 4u;
    int v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
#endif
}

__device__ __forceinline__ int2 load_int2_b2(const void* x) noexcept {
#ifdef __HIP_DEVICE_COMPILE__
    const vega_v2i32_a4 v = *reinterpret_cast<const vega_v2i32_a4 __attribute__((address_space(1)))*>(
        reinterpret_cast<uintptr_t>(x));
    return make_int2(v[0], v[1]);
#else
    int2 v;
    __builtin_memcpy(&v, x, sizeof(v));
    return v;
#endif
}

__device__ __forceinline__ int4 load_int4_b2(const void* x) noexcept {
#ifdef __HIP_DEVICE_COMPILE__
    const vega_v4i32_a4 v = *reinterpret_cast<const vega_v4i32_a4 __attribute__((address_space(1)))*>(
        reinterpret_cast<uintptr_t>(x));
    return make_int4(v[0], v[1], v[2], v[3]);
#else
    int4 v;
    __builtin_memcpy(&v, x, sizeof(v));
    return v;
#endif
}

/* Sticky atomic error mailbox helper (safe inside monolithic hipGraph replay!). */
__device__ __forceinline__ void report_device_error(uint32_t* mailbox, uint32_t code) noexcept {
    if (mailbox != nullptr) {
        atomicCAS(mailbox, 0u, code);
    }
}

/* Finite-safe Q8_1 scale/sum packing (prevents FP16 overflow NaN poisoning). */
__device__ __forceinline__ float q8_1_finite(float x) noexcept {
    return isfinite(x) ? fminf(fmaxf(x, -65504.0f), 65504.0f) : 0.0f;
}

__device__ __forceinline__ int8_t q8_1_quant(float x, float d, float amax) noexcept {
    if (amax == 0.0f || d == 0.0f) return 0;
    const float q = roundf(x / d);
    const int qi = static_cast<int>(fminf(fmaxf(q, -127.0f), 127.0f));
    return static_cast<int8_t>(qi);
}

__device__ __forceinline__ half2 q8_1_ds(float d, float sum) noexcept {
    return __floats2half2_rn(q8_1_finite(d), q8_1_finite(sum));
}

#endif /* device */

} /* namespace vegart */
