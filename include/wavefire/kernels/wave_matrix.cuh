// include/wavefire/kernels/wave_matrix.cuh - what the attention kernels share on RDNA 4's 16 x 16 x 16 matrix instruction: its
// operand types, a transpose of a tile held across a wave, and the attention of one head's rows over a run of keys.
//
// __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c): lane l holds columns 8 * bit4(l) .. + 7 of row l & 15 of `a` (a key's
// channels) and of `b` (a query's), and rows 8 * bit4(l) .. + 7 of column l & 15 of the result: a query's sums over 8 keys.
#pragma once

#include "wavefire/gpu/runtime.hpp"

#include <cstddef>
#include <cstdint>

namespace wavefire::kernels {

using v8f = float __attribute__((ext_vector_type(8)));
using v8h = _Float16 __attribute__((ext_vector_type(8)));

// Lane l holds halves e of eight in column 8 * bit3(l) + e of row 8 * bit4(l) + (l & 7); it ends with rows 8 * bit4(l) + e
// of column l & 15.
__device__ __forceinline__ v8h turn_halves(uint4 w, int lane) {
    uint32_t v[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int bit = 2; bit > 0; --bit) {   // bits 2 and 1 of the lane against the word's
        const bool one = (lane & (1 << bit)) != 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int lo = bit == 2 ? i : 2 * i, hi = lo + bit;   // the words with that bit 0 and 1
            const uint32_t got = __shfl_xor_sync(0xffffffffu, one ? v[lo] : v[hi], 1 << bit);
            v[lo] = one ? got : v[lo];
            v[hi] = one ? v[hi] : got;
        }
    }
    const uint32_t sel = (lane & 1) ? 0x03020706u : 0x05040100u;   // bit 0 against the half
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __builtin_amdgcn_perm(__shfl_xor_sync(0xffffffffu, v[i], 1), v[i], sel);
    v8h r;
    __builtin_memcpy(&r, v, 16);
    return r;
}

/// Bidirectional attention of up to 16 * QT queries [q0, q1) of one head over the keys [k0, k1), in one wave: Q, K and V are
/// that head's fp16 rows [n][W], `scale` includes log2(e). On return o[j] holds rows q0 + 16 j ..: lane l the channels
/// g * 16 + 8 * bit4(l) .. + 7 of row l & 15 in o[j][g]. Rows from q1 on are not meant to be read. A row's bits depend on its own query and the keys alone.
/// A tile of 16 keys goes from memory to registers, then its values: no shared memory, no wait for another wave.
template <int W, int QT>
__device__ __forceinline__ void attend_rows(const __half* __restrict__ Q, const __half* __restrict__ K, const __half* __restrict__ V, int q0,
                                            int q1, int k0, int k1, float scale, v8f (&o)[QT][W / 16]) {
    static_assert(W % 16 == 0);
    constexpr int KS = W / 16;
    const int lane = threadIdx.x & 31, col = lane & 15, half = lane >> 4;
    const auto fetch = [&](const __half* from, int row, int upper, bool ok, uint4 (&x)[KS]) {
        const __half* a = from + (size_t) (ok ? row : k0) * W + upper * 8;
#pragma unroll
        for (int g = 0; g < KS; ++g) {
            const uint4 w = *reinterpret_cast<const uint4*>(a + g * 16);
            x[g] = ok ? w : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    v8h q[QT][KS];
    float m[QT], l[QT];
#pragma unroll
    for (int j = 0; j < QT; ++j) {
        const int row = q0 + 16 * j + col;
        uint4 x[KS];
        fetch(Q, row < q1 ? row : q0, half, true, x);
        __builtin_memcpy(q[j], x, sizeof x);
        m[j] = -INFINITY, l[j] = 0.0f;
#pragma unroll
        for (int g = 0; g < KS; ++g) o[j][g] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
#pragma unroll 1
    for (int pos = k0; pos < k1; pos += 16) {
        const int stop = k1 - pos;   // the tile's keys below it count
        uint4 x[KS];
        v8f s[QT];
        fetch(K, pos + col, half, col < stop, x);
#pragma unroll
        for (int j = 0; j < QT; ++j) {
            s[j] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int g = 0; g < KS; ++g) {
                v8h key;
                __builtin_memcpy(&key, &x[g], 16);
                s[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(key, q[j][g], s[j]);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
        const int vkey = half * 8 + (lane & 7);
        fetch(V, pos + vkey, (lane >> 3) & 1, vkey < stop, x);
        v8h p[QT];
#pragma unroll
        for (int j = 0; j < QT; ++j) {
            float mx = -INFINITY;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s[j][i] = half * 8 + i < stop ? s[j][i] * scale : -INFINITY;
                mx = fmaxf(mx, s[j][i]);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
            const float mn = fmaxf(m[j], mx), fade = m[j] == -INFINITY ? 1.0f : __builtin_amdgcn_exp2f(m[j] - mn);
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float e = __builtin_amdgcn_exp2f(s[j][i] - mn);   // 0 for a key past the end
                sum += e;
                p[j][i] = static_cast<_Float16>(e);
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 16);
            l[j] = l[j] * fade + sum;
            m[j] = mn;
            if (__any_sync(0xffffffffu, fade != 1.0f)) {   // rare after the first tiles; a factor of 1 changes no bit
#pragma unroll
                for (int g = 0; g < KS; ++g) o[j][g] *= fade;
            }
        }
#pragma unroll
        for (int g = 0; g < KS; ++g) {
            __builtin_amdgcn_sched_barrier(0);
            const v8h v = turn_halves(x[g], lane);
#pragma unroll
            for (int j = 0; j < QT; ++j) o[j][g] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v, p[j], o[j][g]);
        }
    }
#pragma unroll
    for (int j = 0; j < QT; ++j)
#pragma unroll
        for (int g = 0; g < KS; ++g) o[j][g] *= 1.0f / l[j];
}

}  // namespace wavefire::kernels
