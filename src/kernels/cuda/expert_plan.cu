// src/kernels/cuda/expert_plan.cu - moe_plan and moe_sort (wavefire/kernels/expert_plan.hpp).
#include "wavefire/kernels/expert_plan.hpp"
#include "wavefire/kernels/expert_plan.cuh"
#include "wavefire/kernels/pdl.hpp"

#include "wavefire/gpu/runtime.hpp"

#include <atomic>
#include <stdexcept>
#include <string>

namespace wavefire::kernels {
namespace {

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// One block of 256 or 512 threads, one thread per expert: the (row, slot) pairs counted by expert; every
// warp scans its experts' counts at once and adds the warps' before it, giving each used expert its group and first entry;
// each pair then takes its place in its group after the pairs before it that chose the same expert (plan_entries). The
// blob table (constant) is staged in shared memory before pdl_wait, the pairs' choices after it.
template <int kPlanThreads>
__global__ void __launch_bounds__(kPlanThreads) moe_plan_kernel(const int32_t* __restrict__ ids, int n, int n_expert,
                                                                 const unsigned long long* __restrict__ blobs, unsigned long long* __restrict__ ptr,
                                                                 int32_t* __restrict__ start, int32_t* __restrict__ n_groups,
                                                                 int32_t* __restrict__ dst, int32_t* __restrict__ tok, int k,
                                                                 uint32_t* __restrict__ tally, unsigned long long* __restrict__ rec_blobs,
                                                                 int32_t* __restrict__ rec_n) {
    extern __shared__ unsigned long long smb[];
    unsigned long long* blob = smb;                                // [n_expert]
    unsigned long long* gblob = smb + n_expert;                    // [n_expert]: group g's blob
    int32_t* count = reinterpret_cast<int32_t*>(smb + 2 * n_expert);   // [n_expert]
    int32_t* first = count + n_expert;                             // [n_expert]: the expert's first entry
    int32_t* wcnt = first + n_expert;                              // [kPlanThreads / 32][n_expert]: plan_entries' counts
    int32_t* sid = wcnt + kPlanThreads / 32 * n_expert;            // [n]: the pairs' experts
    __shared__ int wsum[kPlanThreads / 32][2];                     // each warp's entries and groups
    __shared__ int groups;
    const int e = threadIdx.x, w = e >> 5, lane = e & 31;
    if (e < n_expert) {
        blob[e] = blobs[e];
        count[e] = 0;
    }
    for (int j = e; j < kPlanThreads / 32 * n_expert; j += kPlanThreads) wcnt[j] = 0;
    pdl_wait();
    pdl_launch_dependents();
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int id = ids[i];
        const int x = (unsigned) id < (unsigned) n_expert ? id : -1;
        sid[i] = x;
        if (x >= 0 && blob[x]) atomicAdd(&count[x], 1);
    }
    __syncthreads();
    const int c = e < n_expert ? count[e] : 0;
    int s = c, used = c > 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, s, o), u = __shfl_up_sync(0xffffffffu, used, o);
        if (lane >= o) {
            s += t;
            used += u;
        }
    }
    if (lane == 31) {
        wsum[w][0] = s;
        wsum[w][1] = used;
    }
    __syncthreads();
    int at = 0, g = 0;
    for (int j = 0; j < w; ++j) {
        at += wsum[j][0];
        g += wsum[j][1];
    }
    if (e < n_expert) first[e] = at + s - c;
    if (c > 0) {
        gblob[g + used - 1] = blob[e];
        ptr[g + used - 1] = blob[e];
        start[g + used - 1] = at + s - c;
    }
    if (e == kPlanThreads - 1) {   // the totals
        start[g + used] = at + s;
        start[g + used + 1] = at + s;
        *n_groups = g + used;
        groups = g + used;
    }
    __syncthreads();
    if (rec_blobs && e < kPlanAhead) {   // the window's first groups, for the next window's read-ahead
        const int ng = groups;
        rec_blobs[e] = e < ng ? gblob[e] : 0ull;
        if (e == 0) *rec_n = ng < kPlanAhead ? ng : kPlanAhead;
    }
    if (tally && c)   // a reduction (its result unused), so no thread waits on the load a plain add would make
        atomicAdd(&tally[e], (uint32_t) c);
    plan_entries<kPlanThreads>(sid, n, k, n_expert, blob, first, wcnt, dst, tok);
}

// ---- moe_sort: a stable counting sort of a prompt chunk's (row, slot) pairs by expert
constexpr int kSortPairs = 1024;   // pairs a counting block takes
constexpr int kMaxExpert = 512;

}  // namespace

void moe_plan(const int32_t* ids, int rows, int k, int n_expert, const unsigned long long* blobs, unsigned long long* ptr,
              int32_t* start, int32_t* n_groups, int32_t* dst, int32_t* tok, void* stream, uint32_t* tally,
              unsigned long long* rec_blobs, int32_t* rec_n) {
    const int n = rows * k;
    if (n <= 0) return;
    if (n > kPlanMaxPairs) throw std::runtime_error("moe_plan: more pairs than kPlanMaxPairs");
    if (n_expert <= 0 || n_expert > kMaxExpert) throw std::runtime_error("moe_plan: expert count outside 1..512");
    const auto smem = [](int threads, int experts, int pairs) {
        return (size_t) experts * (2 * sizeof(unsigned long long) + (2 + threads / 32) * sizeof(int32_t)) +
               (size_t) pairs * sizeof(int32_t);
    };
    if (n_expert <= 256) {
        launch_pdl(moe_plan_kernel<256>, dim3(1), dim3(256), smem(256, n_expert, n), (cudaStream_t) stream,
                   ids, n, n_expert, blobs, ptr, start, n_groups, dst, tok, k, tally, rec_blobs, rec_n);
    } else {
        int dev = -1;
        if (cudaGetDevice(&dev) != cudaSuccess) throw std::runtime_error("moe_plan: cannot identify the current device");
        static std::atomic<uint64_t> configured{0};
        const uint64_t bit = dev >= 0 && dev < 64 ? uint64_t(1) << dev : 0;
        if (!bit || !(configured.load(std::memory_order_relaxed) & bit)) {
            // Configure for the maximum on each card, not whichever input happens to launch first.
            if (cudaFuncSetAttribute(moe_plan_kernel<512>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     (int) smem(512, kMaxExpert, kPlanMaxPairs)) != cudaSuccess)
                throw std::runtime_error("moe_plan: cannot reserve shared memory for the 512-expert planner");
            configured.fetch_or(bit, std::memory_order_relaxed);
        }
        launch_pdl(moe_plan_kernel<512>, dim3(1), dim3(512), smem(512, n_expert, n), (cudaStream_t) stream,
                   ids, n, n_expert, blobs, ptr, start, n_groups, dst, tok, k, tally, rec_blobs, rec_n);
    }
    check("moe_plan");
}

}  // namespace wavefire::kernels
