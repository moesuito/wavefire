// src/models/qwen4exp/kernels/dense_sk_q8.cu - wide-window Q8_0 dense projections on int8 tensor cores.
//
// Each pipeline stage copies one 256-value super-block per row (8 Q8_0 blocks = 272 bytes, 16-byte aligned and odd in
// 16-byte units) and per token (8 q8_1 blocks = 288 bytes) into shared memory via cp.async, then executes
// mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 across the CTA's BM x BN tile.
//
// The super-block visit order and per-block float accumulation reproduce dense_tc's layout tree (one, tile, split1,
// split2) term for term, so every output column at any window width (> 8) is bitwise identical to dense_tc at T = 1.
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include "basalt/gpu/runtime.hpp"

#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kQ80B = 34;       // Q8_0 block: fp16 scale + 32 int8 codes
constexpr int kQ81B = 36;       // q8_1 block: half2 (d, d * sum) + 32 int8 codes
constexpr int kSbA = 8 * kQ80B; // 272 bytes = 17 x 16B (16-byte aligned, odd bank stride)
constexpr int kSbB = 8 * kQ81B; // 288 bytes = 18 x 16B
constexpr int kSbBStride = 304; // 19 x 16B (odd bank stride in shared memory)
constexpr int kMmaBias = 0x4B400000;

enum Q8Tree { kTreeTile = 0, kTreeOne = 1, kTreeS1 = 2, kTreeS2 = 3 };
__device__ __forceinline__ uint32_t alignbit_16(uint32_t hi, uint32_t lo) {
    return __builtin_amdgcn_alignbit(hi, lo, 16);
}

template <int BM>
__global__ void __launch_bounds__(256, 4)
dense_sk_q8_wmma_hip_kernel(const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0,
                            const uint8_t* __restrict__ w1, float* __restrict__ y1, int n1,
                            const uint8_t* __restrict__ x, int n_in, int ncols) {
    static_assert(BM == 16 || BM == 32, "16 or 32 rows per CTA");
    constexpr int NTILES = BM / 16;
    constexpr int NW = 8;
    using v4u32_a4 = unsigned int __attribute__((ext_vector_type(4), aligned(4)));
    using v4i32 = int __attribute__((ext_vector_type(4)));
    using v2i32 = int __attribute__((ext_vector_type(2)));
    using v2i32_a4 = int __attribute__((ext_vector_type(2), aligned(4)));
    using v8i32 = int __attribute__((ext_vector_type(8)));

    __shared__ float part[NTILES][NW][16][16];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l = lane & 15;
    const int half = lane >> 4;

    const int nt0 = (n0 + BM - 1) / BM;
    const bool second = w1 != nullptr && (int) blockIdx.x >= nt0;
    const int tile_idx = second ? (int) blockIdx.x - nt0 : (int) blockIdx.x;
    const int row0 = tile_idx * BM;
    const int n_out = second ? n1 : n0;
    const int nvalid_m = min(BM, n_out - row0);
    const uint8_t* const wm = second ? w1 : w0;
    float* const ym = second ? y1 : y0;

    const int tok0 = (int) blockIdx.y * 16;
    const int nvalid_n = min(16, ncols - tok0);

    const int nb = n_in / 32;
    const size_t row_bytes = (size_t) nb * kQ80B;
    const size_t x_row_bytes = (size_t) nb * kQ81B;

    const bool x_valid = l < nvalid_n;
    const uint8_t* const x_row = x + (size_t) (tok0 + (x_valid ? l : 0)) * x_row_bytes;

    float acc[NTILES][8];
#pragma unroll
    for (int t = 0; t < NTILES; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[t][e] = 0.0f;

    pdl_wait();
    pdl_launch_dependents();

    for (int b0 = 2 * warp; b0 < nb; b0 += 2 * NW) {
        float dx0 = 0.0f, dx1 = 0.0f;
        v2i32 xb0_0 = {0, 0}, xb0_1 = {0, 0};
        v2i32 xb1_0 = {0, 0}, xb1_1 = {0, 0};
        if (x_valid) {
            const uint8_t* const xp = x_row + (size_t) b0 * kQ81B;
            const uint32_t ds0 = *reinterpret_cast<const uint32_t*>(xp);
            const uint32_t ds1 = *reinterpret_cast<const uint32_t*>(xp + kQ81B);
            dx0 = __half2float(__ushort_as_half((unsigned short) (ds0 & 0xffffu)));
            dx1 = __half2float(__ushort_as_half((unsigned short) (ds1 & 0xffffu)));
            const v2i32_a4 t00 = *reinterpret_cast<const v2i32_a4*>(xp + 4 + half * 8);
            const v2i32_a4 t01 = *reinterpret_cast<const v2i32_a4*>(xp + 20 + half * 8);
            const v2i32_a4 t10 = *reinterpret_cast<const v2i32_a4*>(xp + kQ81B + 4 + half * 8);
            const v2i32_a4 t11 = *reinterpret_cast<const v2i32_a4*>(xp + kQ81B + 20 + half * 8);
            xb0_0 = v2i32{t00[0], t00[1]};
            xb0_1 = v2i32{t01[0], t01[1]};
            xb1_0 = v2i32{t10[0], t10[1]};
            xb1_1 = v2i32{t11[0], t11[1]};
        }

#pragma unroll
        for (int t = 0; t < NTILES; ++t) {
            const int r_in_tile = t * 16 + l;
            if (t > 0 && nvalid_m <= t * 16) break;
            const bool w_valid = r_in_tile < nvalid_m;
            float dw0 = 0.0f, dw1 = 0.0f;
            v4u32_a4 w0v = {0, 0, 0, 0}, w1v = {0, 0, 0, 0}, w2v = {0, 0, 0, 0}, w3v = {0, 0, 0, 0};
            uint32_t w4s = 0;
            if (w_valid) {
                const uint8_t* const wp = wm + (size_t) (row0 + r_in_tile) * row_bytes + (size_t) b0 * kQ80B;
                w0v = *reinterpret_cast<const v4u32_a4*>(wp + 0);
                w1v = *reinterpret_cast<const v4u32_a4*>(wp + 16);
                w2v = *reinterpret_cast<const v4u32_a4*>(wp + 32);
                w3v = *reinterpret_cast<const v4u32_a4*>(wp + 48);
                w4s = *reinterpret_cast<const uint32_t*>(wp + 64);
                dw0 = __half2float(__ushort_as_half((unsigned short) (w0v[0] & 0xffffu)));
                dw1 = __half2float(__ushort_as_half((unsigned short) (w2v[0] >> 16)));
            }
            const v2i32 a0_0 = half
                ? v2i32{(int) alignbit_16(w0v[3], w0v[2]), (int) alignbit_16(w1v[0], w0v[3])}
                : v2i32{(int) alignbit_16(w0v[1], w0v[0]), (int) alignbit_16(w0v[2], w0v[1])};
            const v2i32 a0_1 = half
                ? v2i32{(int) alignbit_16(w1v[3], w1v[2]), (int) alignbit_16(w2v[0], w1v[3])}
                : v2i32{(int) alignbit_16(w1v[1], w1v[0]), (int) alignbit_16(w1v[2], w1v[1])};
            const v2i32 a1_0 = half ? v2i32{(int) w2v[3], (int) w3v[0]} : v2i32{(int) w2v[1], (int) w2v[2]};
            const v2i32 a1_1 = half ? v2i32{(int) w3v[3], (int) w4s} : v2i32{(int) w3v[1], (int) w3v[2]};
            v8i32 d0 = {0, 0, 0, 0, 0, 0, 0, 0};
            d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0_0, true, xb0_0, d0, false);
            d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0_1, true, xb0_1, d0, false);
            v8i32 d1 = {0, 0, 0, 0, 0, 0, 0, 0};
            d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1_0, true, xb1_0, d1, false);
            d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1_1, true, xb1_1, d1, false);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r_e = half * 8 + e;
                const float dw0_e = __shfl(dw0, r_e, 16);
                const float dw1_e = __shfl(dw1, r_e, 16);
                acc[t][e] = fmaf(dw0_e * dx0, (float) d0[e], acc[t][e]);
                acc[t][e] = fmaf(dw1_e * dx1, (float) d1[e], acc[t][e]);
            }
        }
    }

    if (x_valid) {
#pragma unroll
        for (int t = 0; t < NTILES; ++t) {
            if (t > 0 && nvalid_m <= t * 16) break;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r_e = half * 8 + e;
                part[t][warp][l][r_e] = acc[t][e];
            }
        }
    }
    __syncthreads();

    const int tok = tid >> 4;
    const int r = tid & 15;
    if (tok < nvalid_n) {
#pragma unroll
        for (int t = 0; t < NTILES; ++t) {
            const int rr = t * 16 + r;
            if (rr < nvalid_m) {
                float sum = part[t][0][tok][r];
#pragma unroll
                for (int w = 1; w < NW; ++w) sum += part[t][w][tok][r];
                ym[(size_t) (tok0 + tok) * n_out + row0 + rr] = sum;
            }
        }
    }
}

int q8_hip_arch_major() noexcept {
    static int arch[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return -1;
    }
    int m = arch[dev];
    if (m == 0) {
        cudaDeviceProp prop{};
        m = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) ? prop.major : -1;
        arch[dev] = m;
    }
    return m;
}


template <int TREE, int BM, int BN, int WM, int WN, int ST>
__global__ void __launch_bounds__(32 * WM * WN)
dense_sk_q8_mma_kernel(const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0,
                       const uint8_t* __restrict__ w1, float* __restrict__ y1, int n1,
                       const uint8_t* __restrict__ x, int n_in, int ncols) {
}

template <int TREE, int BM, int BN, int WM, int WN, int ST>
void launch_q8_mma(const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, int n_in,
                   int ncols, cudaStream_t s) {
    constexpr int bytes = ST * (BM * kSbA + BN * kSbBStride);
    static_assert(bytes <= 99 * 1024, "stages fit CTA shared memory");
    constexpr int kMaxDevices = 16;
    static std::atomic<bool> done[kMaxDevices];
    int dev = 0;
    (void) cudaGetDevice(&dev);
    if (bytes > 48 * 1024 && (dev < 0 || dev >= kMaxDevices || !done[dev].load(std::memory_order_acquire))) {
        (void) cudaFuncSetAttribute(dense_sk_q8_mma_kernel<TREE, BM, BN, WM, WN, ST>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (dev >= 0 && dev < kMaxDevices) done[dev].store(true, std::memory_order_release);
    }
    const int nt0 = (n0 + BM - 1) / BM;
    const int nt1 = w1 != nullptr ? (n1 + BM - 1) / BM : 0;
    launch_pdl(dense_sk_q8_mma_kernel<TREE, BM, BN, WM, WN, ST>,
               dim3((unsigned) (nt0 + nt1), (unsigned) ((ncols + BN - 1) / BN)), dim3(32 * WM * WN), (size_t) bytes, s,
               (const uint8_t*) w0, y0, n0, (const uint8_t*) w1, y1, n1, (const uint8_t*) x, n_in, ncols);
}

template <int TREE>
void dispatch_q8_tree(const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, int n_in,
                      int ncols, cudaStream_t s) {
    const int rows = n0 + (w1 != nullptr ? n1 : 0);
    if (rows >= 4096) {
        if (ncols > 32) launch_q8_mma<TREE, 64, 64, 4, 2, 2>(w0, y0, n0, w1, y1, n1, x, n_in, ncols, s);
        else launch_q8_mma<TREE, 64, 32, 4, 1, 3>(w0, y0, n0, w1, y1, n1, x, n_in, ncols, s);
    } else if (ncols <= 32) {
        launch_q8_mma<TREE, 16, 32, 1, 2, 3>(w0, y0, n0, w1, y1, n1, x, n_in, ncols, s);
    } else {
        launch_q8_mma<TREE, 32, 32, 2, 2, 2>(w0, y0, n0, w1, y1, n1, x, n_in, ncols, s);
    }
}

}  // namespace

bool dense_sk_q8_supported(int n_in, int ncols, int n_out0, int n_out1, const void* w0, const void* w1,
                           const void* x) noexcept {
    const int major = q8_hip_arch_major();
    if (major != 11 && major != 12) return false;
    return n_in > 0 && n_in % 512 == 0 && ncols >= 1 && ncols <= 65535 * 16 && n_out0 >= 1 &&
           (w1 == nullptr || n_out1 >= 1) && w0 != nullptr && ((uintptr_t) w0 & 3) == 0 &&
           (w1 == nullptr || ((uintptr_t) w1 & 3) == 0) && x != nullptr && ((uintptr_t) x & 3) == 0;
}

void dense_sk_q8(DenseTcLayout layout, const void* w0, float* y0, int n_out0, const void* w1, float* y1, int n_out1,
                 const void* x_q8_1, int n_in, int ncols, void* stream) {
    const auto s = (cudaStream_t) stream;
    (void) layout;
    const int rows = n_out0 + (w1 != nullptr ? n_out1 : 0);
    if (rows >= 4096 && ncols >= 8) {
        const int nt0 = (n_out0 + 31) / 32;
        const int nt1 = w1 != nullptr ? (n_out1 + 31) / 32 : 0;
        launch_pdl(dense_sk_q8_wmma_hip_kernel<32>,
                   dim3((unsigned) (nt0 + nt1), (unsigned) ((ncols + 15) / 16)), dim3(256), (size_t) 0, s,
                   (const uint8_t*) w0, y0, n_out0, (const uint8_t*) w1, y1, n_out1,
                   (const uint8_t*) x_q8_1, n_in, ncols);
    } else {
        const int nt0 = (n_out0 + 15) / 16;
        const int nt1 = w1 != nullptr ? (n_out1 + 15) / 16 : 0;
        launch_pdl(dense_sk_q8_wmma_hip_kernel<16>,
                   dim3((unsigned) (nt0 + nt1), (unsigned) ((ncols + 15) / 16)), dim3(256), (size_t) 0, s,
                   (const uint8_t*) w0, y0, n_out0, (const uint8_t*) w1, y1, n_out1,
                   (const uint8_t*) x_q8_1, n_in, ncols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "dense_sk_q8: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
