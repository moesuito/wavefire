// src/models/qwen4exp/kernels/dec_moe_vram.cu - the VRAM share's pair kernels and their launch (see dec_moe_vram.hpp), on dec_moe.cuh's device code.
#include "dec_moe_prelude.cuh"
#include "dec_moe_vram.hpp"

namespace wavefire::kernels {

// cooperative: the grid is resident at once (the down items wait on other blocks' gate/up items)
template<typename F>
void dm_vram_launch(F kernel, int blocks, void* stream, const DmPlan* plan, const block_q8_1* xq, NativeExpertLayout L,
                    float* gate, float* up, float* out, unsigned int* sync) {
    int dev = 0, coop = 0;
    (void) cudaGetDevice(&dev);
    (void) cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev);
    void* params[] = {&plan, &xq, &L, &gate, &up, &out, &sync};
    const cudaError_t e = coop
        ? cudaLaunchCooperativeKernel((const void*) kernel, dim3((unsigned) blocks), dim3(kDmThreads),
                                      params, 0, (cudaStream_t) stream)
        : cudaLaunchKernel((const void*) kernel, dim3((unsigned) blocks), dim3(kDmThreads),
                           params, 0, (cudaStream_t) stream);
    if (e != cudaSuccess) {
        wavefire::log::error("wavefire", "dec_moe_vram: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

int dm_vram_pair_launch(const NativeExpertLayout& L, bool tma, const DmPlan* plan, const block_q8_1* xq, float* gate,
                        float* up, float* out, unsigned int* sync, void* stream) {
    int blocks = 0;
    if (tma) {
        return blocks;
    }
    switch (L.gu_type * 100 + L.d_type) {
#define DM_V(TG, TD) case TG * 100 + TD: \
        blocks = dm_vram_blocks<TG, TD>(); \
        if (blocks > 0) dm_vram_launch(dm_vram_kernel<TG, TD>, blocks, stream, plan, xq, L, gate, up, out, sync); \
        break;
        DM_PAIRS(DM_V)
#undef DM_V
        default: break;
    }
    return blocks;
}

}  // namespace wavefire::kernels
