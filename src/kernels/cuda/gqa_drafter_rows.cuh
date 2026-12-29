// src/kernels/cuda/gqa_drafter_rows.cuh - a block drafter's attention (gqa_window_attn_segs with `wide`, heads of 128 over an fp16
// cache) on RDNA 4's matrix units.  Included by gqa_attn.cu, inside its namespaces.
//
// A wave takes one query head of one segment's block, up to 16 rows, over one split of the keys: the rows are the
// instruction's columns.  A tile of 16 keys and values goes from memory to registers; while they are on their way the
// processor has seven other waves to run, which is why the kernel keeps to 192 registers.  Nothing passes through shared memory and
// nothing waits for another wave.  It writes what decode_mma_kernel writes, for
// decode_merge_kernel.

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

// grid (splits, query heads, segments)
__global__ void __launch_bounds__(32) drafter_rows_kernel(const float* q, int n_head, int n_kv, const DecSegs segs, int n_chunks, float scale,
                                                          float* part) {
    pdl_launch_dependents();
    pdl_wait();
    constexpr int HD = 128, KS = HD / 16;
    const int gx = gridDim.x, split = blockIdx.x, h = blockIdx.y, k = blockIdx.z, kvh = h / (n_head / n_kv);
    const int lane = threadIdx.x, col = lane & 15, half = lane >> 4, h7 = half * 8 + (lane & 7), up = (lane >> 3) & 1;
    const Range r = segs.r[k];
    const int T = segs.row0[k + 1] - segs.row0[k];
    const bool mine = col < T;
    const int64_t p0 = row_pos0(r), base = row_base_from(r, p0);
    const int64_t lo = row_lo(r, mine ? col : 0), hi = row_hi(r, mine ? col : 0);   // this lane's row
    const int64_t from = row_lo(r, 0), to = row_hi(r, T - 1);                       // every row's keys lie in [from, to)
    const __half *kc = segs.kc[k] + (size_t) kvh * HD, *vc = segs.vc[k] + (size_t) kvh * HD;

    v8h qt[KS];
    {
        const float* at = q + ((size_t) (segs.row0[k] + (mine ? col : 0)) * n_head + h) * HD + half * 8;
#pragma unroll
        for (int g = 0; g < KS; ++g) {
            const float4 a = reinterpret_cast<const float4*>(at + g * 16)[0], b = reinterpret_cast<const float4*>(at + g * 16)[1];
            const float f[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) qt[g][i] = static_cast<_Float16>(mine ? f[i] : 0.0f);
        }
    }
    // 8 halves of each 16 channels of a tile's key `key`, from the upper 8 or the lower; zeros where no row looks
    const uint32_t cap = (uint32_t) r.cap;
    const auto fetch = [&](const __half* c, int64_t pos, int key, int upper, uint4 (&o)[KS]) {
        const bool ok = key >= (int) (from - pos) && key < (int) min(to - pos, (int64_t) 16);
        uint32_t cell = ok ? (uint32_t) pos % cap + (uint32_t) key : 0u;
        cell = cell >= cap ? cell - cap : cell;
        const __half* a = c + (size_t) (cell * (uint32_t) (n_kv * HD)) + upper * 8;
#pragma unroll
        for (int g = 0; g < KS; ++g) {
            const uint4 w = *reinterpret_cast<const uint4*>(a + g * 16);
            o[g] = ok ? w : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    v8f o[KS];
#pragma unroll
    for (int g = 0; g < KS; ++g) o[g] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = -INFINITY, l = 0.0f;
    const auto work = [&](int64_t pos) {
        uint4 x[KS];   // the tile's keys, then its values: one after the other, for the registers
        fetch(kc, pos, col, half, x);
        v8f s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int g = 0; g < KS; ++g) {
            v8h key;
            __builtin_memcpy(&key, &x[g], 16);
            s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(key, qt[g], s);
        }
        const int skip = (int) (lo - pos), stop = mine ? (int) min(hi - pos, (int64_t) 16) : 0;   // the keys this row sees
        __builtin_amdgcn_sched_barrier(0);
        fetch(vc, pos, h7, up, x);
        float mx = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int key = half * 8 + i;
            s[i] = key >= skip && key < stop ? s[i] * scale : -INFINITY;
            mx = fmaxf(mx, s[i]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        const bool active = mx != -INFINITY;
        const float mn = active ? fmaxf(m, mx) : m, fade = !active || m == -INFINITY ? 1.0f : exp2f(m - mn);
        v8h pt;
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float e = active ? __builtin_amdgcn_exp2f(s[i] - mn) : 0.0f;   // 0 for a masked key
            sum += e;
            pt[i] = static_cast<_Float16>(e);
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 16);
        l = l * fade + sum;
        m = mn;
#pragma unroll
        for (int g = 0; g < KS; ++g) {
            __builtin_amdgcn_sched_barrier(0);   // a piece of the values turns when its product runs
            o[g] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(turn_halves(x[g], lane), pt, o[g] * fade);
        }
    };
    // the split's chunks base + split, base + split + gx, ..: their tiles that hold a key of some row
    const int64_t end = min(base + n_chunks, (to + CHUNK - 1) / CHUNK);
    const auto tile_from = [&](int64_t pos) {   // the first such tile from `pos` on, or -1
        for (;;) {
            if (pos % CHUNK == 0 && (pos / CHUNK - base) % gx != split) pos += (int64_t) (gx - 1) * CHUNK;   // the end of a chunk
            if (pos >= end * CHUNK) return (int64_t) -1;
            if (pos + 16 > from) return pos < to ? pos : (int64_t) -1;
            pos += 16;
        }
    };
    for (int64_t at = tile_from((base + split) * CHUNK); at >= 0; at = tile_from(at + 16)) work(at);
#pragma unroll
    for (int g = 0; g < KS; ++g) asm volatile("" : : "v"(o[g][0]));   // the products read every lane: keep them out of the branch
    if (!mine) return;
    float* w = part + (((size_t) (segs.row0[k] + col) * n_head + h) * gx + split) * (HD + 2);
    if (half == 0) {
        w[0] = m == -INFINITY ? kNeg : m;
        w[1] = l;
    }
#pragma unroll
    for (int g = 0; g < KS; ++g) {
        float4* d = reinterpret_cast<float4*>(w + 2 + g * 16 + half * 8);
        d[0] = make_float4(o[g][0], o[g][1], o[g][2], o[g][3]);
        d[1] = make_float4(o[g][4], o[g][5], o[g][6], o[g][7]);
    }
}
