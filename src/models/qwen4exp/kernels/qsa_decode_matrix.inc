// qsa_decode_matrix.inc - a chunk of the decode attention over an NVFP4 cache on RDNA 4's matrix units, for eight query heads
// a key head (included by qsa_decode_attn_body.inc).  It writes what attn_chunk_kernel writes, for the same merge.
//
// A block takes the 64 cells of a chunk for one row and one key head, half of the 256 channels a wave.  Keys and values go
// from memory to registers.  A matrix instruction has 16 columns and there are 8 query heads, so the queries, and then the
// probabilities, come in two fp16 terms, the second in the other 8 columns.  A cache's value is an E2M1 code times an E4M3
// scale: exact in fp16.  Sums are fp32.

using v8f = float __attribute__((ext_vector_type(8)));
using v8h = _Float16 __attribute__((ext_vector_type(8)));

// Bytes 0 and 1 (`up` false) or 2 and 3 of `w`, each in the upper byte of a half.
__device__ __forceinline__ uint32_t nvfp4_spread(uint32_t w, bool up) {
    return __builtin_amdgcn_perm(w, w, up ? 0x030c020cu : 0x010c000cu);
}
// The E2M1 codes in the low (`up` false) or high nibbles of the two bytes nvfp4_spread placed, as two fp16: the upper byte of
// 0 .5 1 1.5 2 3 4 6 from an eight-byte table, the lower one is 0.
__device__ __forceinline__ uint32_t nvfp4_pair(uint32_t t, bool up) {
    const uint32_t at = ((up ? t >> 4 : t) & 0x07000700u) | 0x000c000cu;
    return __builtin_amdgcn_perm(0x46444240u, 0x3e3c3800u, at) | ((up ? t : t << 4) & 0x80008000u);
}
// The codes of eight bytes' low or high nibbles, in byte order.
__device__ __forceinline__ v8h nvfp4_codes(const uint2& w, bool up) {
    const uint32_t o[4] = {nvfp4_pair(nvfp4_spread(w.x, false), up), nvfp4_pair(nvfp4_spread(w.x, true), up),
                           nvfp4_pair(nvfp4_spread(w.y, false), up), nvfp4_pair(nvfp4_spread(w.y, true), up)};
    v8h r;
    __builtin_memcpy(&r, o, 16);
    return r;
}

// A block's two E4M3 scales as two fp16: an E4M3's bits, seven up, are the fp16 of its value over 256.
__device__ __forceinline__ uint32_t nvfp4_scales(uint32_t d) {
    using v2h = _Float16 __attribute__((ext_vector_type(2)));
    const uint32_t x = ((d & 0xffu) | ((d & 0xff00u) << 8)) << 7;
    v2h h;
    __builtin_memcpy(&h, &x, 4);
    h *= (_Float16) 256.0f;
    uint32_t r;
    __builtin_memcpy(&r, &h, 4);
    return r;
}

// Lane l holds byte e of eight in column 8 * bit3(l) + e of row 8 * bit4(l) + (l & 7); it ends with rows 8 * bit4(l) + e of
// column l & 15.
__device__ __forceinline__ uint2 nvfp4_turn(uint2 w, int lane) {
    {   // bit 2 of the lane against the word
        const bool one = (lane & 4) != 0;
        const uint32_t got = __shfl_xor_sync(0xffffffffu, one ? w.x : w.y, 4);
        w = one ? make_uint2(got, w.y) : make_uint2(w.x, got);
    }
    {   // bit 1 against the half of a word
        const uint32_t sel = (lane & 2) ? 0x03020706u : 0x05040100u;
        const uint32_t a = __shfl_xor_sync(0xffffffffu, w.x, 2), b = __shfl_xor_sync(0xffffffffu, w.y, 2);
        w = make_uint2(__builtin_amdgcn_perm(a, w.x, sel), __builtin_amdgcn_perm(b, w.y, sel));
    }
    // bit 0 against the byte of a half
    const uint32_t sel = (lane & 1) ? 0x03070105u : 0x06020400u;
    const uint32_t a = __shfl_xor_sync(0xffffffffu, w.x, 1), b = __shfl_xor_sync(0xffffffffu, w.y, 1);
    return make_uint2(__builtin_amdgcn_perm(a, w.x, sel), __builtin_amdgcn_perm(b, w.y, sel));
}

__global__ void __launch_bounds__(64) attn_matrix_chunk_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                                                               const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale,
                                                               float* __restrict__ part_acc, float* __restrict__ part_m,
                                                               float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    static_assert(G == 8 && HD == 256 && CHUNK == 64);
    constexpr int TILES = CHUNK / 16, BLOCKS = HD / 32 / 2, CH = HD / 2;       // a wave's blocks of 32 channels, its channels
    constexpr uint32_t FB = (HD / QK4_0) * (uint32_t) sizeof(block_q4_0);     // a head's row
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float part[2][G][CHUNK];                 // each wave's share of the scores
    __shared__ __align__(16) _Float16 vs[2][TILES][2 * BLOCKS][16];   // the values' scales by group and cell
    __shared__ int srow[CHUNK];
    const int chunk = blockIdx.x, kvh = blockIdx.y, slot = kvh * n_chunks + chunk;
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5, col = lane & 15, half = lane >> 4, h = lane & 7;
    const bool first = col < G;   // a column of the first terms
    const int c0 = chunk * CHUNK, n_here = min(CHUNK, step[kStepWidth] - c0);
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    {
        int r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t], page = p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;   // -1: masked
    }
    __syncthreads();

    // A tile's keys: a lane has cell `col` and 8 of 16 columns.  Its values: as nvfp4_turn takes them.
    uint2 kc[TILES][BLOCKS], vc[TILES][BLOCKS];
    uint32_t kd[TILES][BLOCKS], vd[TILES][BLOCKS];   // a block's two scales
    const int vcell = half * 8 + h, vcol = (lane >> 3) & 1;
#pragma unroll
    for (int u = 0; u < TILES; ++u) {
        const uint32_t at = (uint32_t) (wave * BLOCKS) * (uint32_t) sizeof(block_q4_0);
        const uint8_t* k = p.k_q4 + ((uint32_t) max(srow[u * 16 + col], 0) * FB + at);
        const uint8_t* v = p.v_q4 + ((uint32_t) max(srow[u * 16 + vcell], 0) * FB + at);
        const uint8_t *kq = k + half * 8, *vq = v + vcol * 8;
#pragma unroll
        for (int b = 0; b < BLOCKS; ++b) {
            constexpr int Z = (int) sizeof(block_q4_0);
            kd[u][b] = nvfp4_scales(*reinterpret_cast<const uint16_t*>(k + b * Z));
            vd[u][b] = nvfp4_scales(*reinterpret_cast<const uint16_t*>(v + b * Z));
            __builtin_memcpy(&kc[u][b], kq + b * Z + 2, 8);
            __builtin_memcpy(&vc[u][b], vq + b * Z + 2, 8);
        }
    }
    const auto fp16 = [](float x) { return static_cast<_Float16>(x); };
    const auto scale_of = [](uint32_t d, int group) {
        const unsigned short x = (unsigned short) (group ? d >> 16 : d);
        _Float16 r;
        __builtin_memcpy(&r, &x, 2);
        return r;
    };

    v8f s[TILES];
    {
        v8h qt[2 * BLOCKS];
        const float* from = q + (size_t) (kvh * G + h) * HD + wave * CH + half * 8;
#pragma unroll
        for (int g = 0; g < 2 * BLOCKS; ++g) {
            const float4 x = reinterpret_cast<const float4*>(from + g * 16)[0], y = reinterpret_cast<const float4*>(from + g * 16)[1];
            const float f[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const _Float16 a = fp16(f[i]);
                qt[g][i] = first ? a : fp16(f[i] - (float) a);
            }
        }
#pragma unroll
        for (int u = 0; u < TILES; ++u) {
            s[u] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            __builtin_amdgcn_sched_barrier(0);   // a tile's codes open when their products run
#pragma unroll
            for (int g = 0; g < 2 * BLOCKS; ++g)
                s[u] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(nvfp4_codes(kc[u][g >> 1], g & 1) * scale_of(kd[u][g >> 1], g & 1), qt[g], s[u]);
        }
    }
#pragma unroll
    for (int u = 0; u < TILES; ++u) {
#pragma unroll
        for (int i = 0; i < 8; ++i) s[u][i] += __shfl_xor_sync(0xffffffffu, s[u][i], 8);
        if (first) {
            float4* to = reinterpret_cast<float4*>(&part[wave][h][u * 16 + half * 8]);
            to[0] = make_float4(s[u][0], s[u][1], s[u][2], s[u][3]);
            to[1] = make_float4(s[u][4], s[u][5], s[u][6], s[u][7]);
        }
        if (vcol == 0) {
#pragma unroll
            for (int g = 0; g < 2 * BLOCKS; ++g) vs[wave][u][g][vcell] = scale_of(vd[u][g >> 1], g & 1);
        }
    }
    __syncthreads();

    // the scores of head h, its softmax over the chunk; every lane of its columns has them
    float m = -INFINITY;
#pragma unroll
    for (int u = 0; u < TILES; ++u) {
        const float4* a = reinterpret_cast<const float4*>(&part[0][h][u * 16 + half * 8]);
        const float4* b = reinterpret_cast<const float4*>(&part[1][h][u * 16 + half * 8]);
        const float4 a0 = a[0], a1 = a[1], b0 = b[0], b1 = b[1];
        s[u] = v8f{a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w, a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s[u][i] = srow[u * 16 + half * 8 + i] >= 0 ? s[u][i] * scale : -INFINITY;
            m = fmaxf(m, s[u][i]);
        }
    }
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 16));
    const bool any = m != -INFINITY;
    float l = 0.0f;
    v8h pt[TILES];
#pragma unroll
    for (int u = 0; u < TILES; ++u)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float e = any && s[u][i] != -INFINITY ? __expf(s[u][i] - m) : 0.0f;
            const _Float16 a = fp16(e);
            l += e;
            pt[u][i] = first ? a : fp16(e - (float) a);
        }
    l += __shfl_xor_sync(0xffffffffu, l, 16);

    v8f o[2 * BLOCKS];
#pragma unroll
    for (int g = 0; g < 2 * BLOCKS; ++g) o[g] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int u = 0; u < TILES; ++u)
#pragma unroll
        for (int b = 0; b < BLOCKS; ++b) {
            __builtin_amdgcn_sched_barrier(0);
            const uint2 w = nvfp4_turn(vc[u][b], lane);
#pragma unroll
            for (int up = 0; up < 2; ++up) {
                const uint4 raw = *reinterpret_cast<const uint4*>(&vs[wave][u][2 * b + up][half * 8]);
                v8h sc;
                __builtin_memcpy(&sc, &raw, 16);
                o[2 * b + up] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(nvfp4_codes(w, up) * sc, pt[u], o[2 * b + up]);
            }
        }
#pragma unroll
    for (int g = 0; g < 2 * BLOCKS; ++g)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[g][i] += __shfl_xor_sync(0xffffffffu, o[g][i], 8);
    if (!first) return;
    const size_t head = (size_t) slot * G + (size_t) h;
    if (wave == 0 && half == 0) { part_m[head] = any ? m : -FLT_MAX; part_l[head] = l; }
    float4* to = reinterpret_cast<float4*>(part_acc + head * HD + wave * CH + half * 8);
#pragma unroll
    for (int g = 0; g < 2 * BLOCKS; ++g) {
        to[g * 4] = make_float4(o[g][0], o[g][1], o[g][2], o[g][3]);
        to[g * 4 + 1] = make_float4(o[g][4], o[g][5], o[g][6], o[g][7]);
    }
}
