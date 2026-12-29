// src/models/museglimmer/kernels/kv_fp4.cuh - the NVFP4 KV cache's rows (KvType::N4), as Meta publishes it for the global
// layers: groups of 16 channels, each an E4M3 scale (the group's largest |value| / 6, rounded to nearest E4M3) and E2M1
// codes rounded to nearest (ties to even) against the decoded scale, no tensor scale. A code's value times its scale is
// exact in fp16, so decoding to fp16 rounds nothing. The format's layout is kernels.hpp's kv_cell_bytes. Device inlines.
#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace wavefire::models::museglimmer {

/// The E4M3 scale byte of a group of 16 whose largest magnitude is `amax`: amax / 6 to nearest, at least the smallest
/// positive E4M3 (2^-9, so an all-zero group's scale is a valid divisor).
__device__ __forceinline__ uint32_t kv4_scale_code(float amax) {
    return (uint32_t) __nv_cvt_float_to_fp8(fmaxf(amax, 6.0f * 0.001953125f) / 6.0f, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float kv4_scale_value(uint32_t code) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) code, __NV_E4M3)));
}

/// The E2M1 code (magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6 as 0..7, bit 3 the sign) nearest `v`, ties to the even code; |v| is
/// at most 6.
__device__ __forceinline__ uint32_t kv4_code(float v) {
    const float a = fabsf(v);
    uint32_t m;
    if (a <= 0.25f) m = 0;
    else if (a < 0.75f) m = 1;
    else if (a <= 1.25f) m = 2;
    else if (a < 1.75f) m = 3;
    else if (a <= 2.5f) m = 4;
    else if (a < 3.5f) m = 5;
    else if (a <= 5.0f) m = 6;
    else m = 7;
    return m | ((__float_as_uint(v) >> 31) << 3);
}

/// Eight channels from four code bytes (channel 2i in byte i's low nibble) and their group's scale byte, as four fp16 pairs.
__device__ __forceinline__ uint4 kv4_decode8(uint32_t codes, uint32_t scale_code) {
    // Without a branch, so a tile's loads need not wait for each other. A code's fp16 pattern has a zero low byte: a byte
    // shuffle looks up four high bytes at once and the signs go on beside them. The scale's bits read as an fp32 of exponent
    // bias 127 are off by 2^120, a zero exponent included.
    const float s = __uint_as_float((scale_code & 0x7fu) << 20) * 0x1p120f;
    const __half2 s2 = __floats2half2_rn(s, s);
    constexpr uint32_t kHi = 0x46444240u, kLo = 0x3e3c3800u;   // 2, 3, 4, 6 and 0, .5, 1, 1.5
    const uint32_t even = __builtin_amdgcn_perm(kHi, kLo, codes & 0x07070707u) | ((codes << 4) & 0x80808080u);
    const uint32_t odd = __builtin_amdgcn_perm(kHi, kLo, (codes >> 4) & 0x07070707u) | (codes & 0x80808080u);
    const auto pair = [&](uint32_t sel) {   // {0, even byte e, 0, odd byte e}
        const uint32_t h = __builtin_amdgcn_perm(odd, even, sel);
        const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&h), s2);
        return *reinterpret_cast<const uint32_t*>(&v);
    };
    return make_uint4(pair(0x040c000cu), pair(0x050c010cu), pair(0x060c020cu), pair(0x070c030cu));
}

/// The same eight channels as E4M3, in order: a scale's byte moved by each magnitude's exponent, looked up. Only 1.5, 3 and 6
/// times a scale round (to nearest even). A scale outside [2^-6, 80] is taken as the nearest one inside.
__device__ __forceinline__ uint2 kv4_decode8_fp8(uint32_t codes, uint32_t scale_code) {
    const uint32_t sc = min(max(scale_code & 0x7fu, 8u), 106u);
    const uint32_t up = (0x44555554u >> (4 * (sc & 7u))) & 7u;   // from a scale's code to 1.5 times the scale's
    const uint32_t lo = sc * 0x01010100u - 0x0800u + (up << 24), hi = sc * 0x01010101u + 0x10100808u + up * 0x01000100u;
    const uint32_t even = __builtin_amdgcn_perm(hi, lo, codes & 0x07070707u) | ((codes << 4) & 0x80808080u);
    const uint32_t odd = __builtin_amdgcn_perm(hi, lo, (codes >> 4) & 0x07070707u) | (codes & 0x80808080u);
    return make_uint2(__builtin_amdgcn_perm(odd, even, 0x05010400u), __builtin_amdgcn_perm(odd, even, 0x07030602u));
}

}  // namespace wavefire::models::museglimmer
