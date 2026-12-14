// Only the Q64 tiles flagged by the fast exact kernel enter this path.
// Use the four column-warp reduction order of packed_retry.retry on SM80.
namespace online_retry {
constexpr float scale = 0.12751743082459868f;
constexpr unsigned full = 0xffffffffu;
using Slot = uint4[2][1024];

__device__ __forceinline__ void fetch(uint4 *dst, const uint4 *src) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int t = 8 * j + threadIdx.x / 16;
        int m = t * 16 + ((threadIdx.x % 16) ^ (t & 7));
        unsigned addr = __cvta_generic_to_shared(dst + m);
        asm volatile(COPY_GLOBAL " [%0],[%1],16;" ::"r"(addr), "l"(src + 128 * j + threadIdx.x));
    }
}

template <bool Summary>
__device__ __forceinline__ void update(const A (&q)[8], Slot &kv, uint4 *low_value,
                                       const float *log_size, const bool *mask, int tile, int pages,
                                       int length, float (&mx)[2], float (&den)[2], Four (&out)[16]) {
    int lane = threadIdx.x % 32;
    Four z[8] = {};
#pragma unroll
    for (int k = 0; k < 8; k++) {
#pragma unroll
        for (int n = 0; n < 4; n++) {
            uint4 v = frag<false>(kv[0], n, k, lane);
            mma(z[2 * n], q[k], B{{v.x, v.y}});
            mma(z[2 * n + 1], q[k], B{{v.z, v.w}});
        }
    }
#pragma unroll
    for (int n = 0; n < 8; n++) {
        if constexpr (Summary) {
            int page = 16 * tile + (n / 4) * 8 + 4 * (n & 1) + (lane & 3);
            int p = min(page, pages - 1);
            float2 bias = reinterpret_cast<const float2 *>(log_size)[p * 2 + (n / 2) % 2];
            bool skip = page >= pages || mask[p];
#pragma unroll
            for (int r = 0; r < 2; r++) {
                z[n].x[2 * r] = skip ? -CUDART_INF_F : __fmaf_rn(z[n].x[2 * r], scale, bias.x) + 4.f;
                z[n].x[2 * r + 1] =
                    skip ? -CUDART_INF_F : __fmaf_rn(z[n].x[2 * r + 1], scale, bias.y) + 4.f;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; j++)
                z[n].x[j] =
                    8 * n + 2 * (lane % 4) + (j & 1) < length ? z[n].x[j] * scale : -CUDART_INF_F;
        }
    }
    // Summary dot operands have kWidth 4 in the reference. Two adjacent
    // MMA instructions consume alternate BF16 pairs from each 32-token slab.
    A hi[4], lo[4];
    float fade[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
        float next = mx[r];
#pragma unroll
        for (int n = 0; n < 8; n++)
            next = fmaxf(next, fmaxf(z[n].x[2 * r], z[n].x[2 * r + 1]));
        next = fmaxf(next, __shfl_xor_sync(full, next, 2));
        next = fmaxf(next, __shfl_xor_sync(full, next, 1));
        fade[r] = exp2ptx(mx[r] - next);
        mx[r] = next;
        float part[4];
#pragma unroll
        for (int d = 0; d < 2; d++) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int n = j + d * 4;
                float x = exp2ptx(z[n].x[2 * r] - next), y = exp2ptx(z[n].x[2 * r + 1] - next);
                if (!d)
                    part[j] = x + y;
                else
                    part[j] = (part[j] + x) + y;
                unsigned a = pairbf(x, y);
                hi[n / 2].x[2 * (n & 1) + r] = a;
                lo[n / 2].x[2 * (n & 1) + r] =
                    pairbf(x - __uint_as_float(a << 16), y - __uint_as_float(a & 0xffff0000u));
            }
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            if constexpr (!Summary)
                part[j] += __shfl_xor_sync(full, part[j], 2);
            part[j] += __shfl_xor_sync(full, part[j], 1);
        }
        // For summaries the XOR-2 pairs live in registers after packing.
        // Lane XOR-2 completes the cross-warp stage of the original sum.
        float sum = (part[0] + part[2]) + (part[1] + part[3]);
        if constexpr (Summary)
            sum += __shfl_xor_sync(full, sum, 2);
        den[r] = __fmaf_rn(den[r], fade[r], sum);
    }
    if constexpr (Summary) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
    }

#pragma unroll
    for (int n = 0; n < 16; n += 2) {
        Four a = {}, b = {};
#pragma unroll
        for (int pass = 0; pass < (Summary ? 2 : 1); pass++) {
#pragma unroll
            for (int k = 0; k < 4; k++) {
                auto v = frag<true>(pass ? low_value : kv[1], k, n / 2, lane);
                mma(a, hi[k], B{{v.x, v.y}});
                mma(b, hi[k], B{{v.z, v.w}});
            }
#pragma unroll
            for (int k = 0; k < 4; k++) {
                auto v = frag<true>(pass ? low_value : kv[1], k, n / 2, lane);
                mma(a, lo[k], B{{v.x, v.y}});
                mma(b, lo[k], B{{v.z, v.w}});
            }
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            out[n].x[j] = __fmaf_rn(out[n].x[j], fade[j / 2], a.x[j]);
            out[n + 1].x[j] = __fmaf_rn(out[n + 1].x[j], fade[j / 2], b.x[j]);
        }
    }
}

__global__ void replay(const int *flags, const bf *qsrc, const bf *k, const bf *v, const int *ids,
                       const bool *mask, const int *starts, const int *lengths, const float *ls,
                       const uint4 *vk, bf *dst, int pages, int count) {
    int t = blockIdx.x, h = blockIdx.y, H = gridDim.y, b = h * gridDim.x + t;
    if (!flags[b])
        return;
    int w = threadIdx.x / 32, l = threadIdx.x % 32, g = l / 4, pair = l % 4;
    int row = t * 64 + w * 16 + g;
    extern __shared__ uint4 mem[];
    Slot *slots = reinterpret_cast<Slot *>(mem);
    __shared__ int2 meta[80];
    if (threadIdx.x < count) {
        int id = ids[b * count + threadIdx.x];
        meta[threadIdx.x] = make_int2((starts[id] * H + h) * 16, lengths[id]);
    }
    __syncthreads();
    copy_native<true>(slots[0], k, v, meta[0].x, h, H, meta[0].y);
    asm volatile("cp.async.commit_group;" ::: "memory");
    A q[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
#pragma unroll
        for (int i = 0; i < 4; i++)
            q[j].x[i] =
                packed(qsrc + ((row + 8 * (i % 2)) * H + h) * 128 + 16 * j + (i / 2) * 8 + 2 * pair);
    }
    Four out[16] = {};
    float mx[2] = {-1.e30f, -1.e30f}, den[2] = {};
    int parts = (pages + 15) / 16;
    vk += h * parts * 3072;
    // Stream exact pages in LUT order, then 16 pages of representatives
    // at a time. The last exact iteration prefetches summary tile zero.
    for (int step = 0; step < count; step++) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        Slot &next = slots[1 - (step & 1)];
        if (step + 1 < count) {
            int2 new_meta = meta[step + 1];
            copy_native<true>(next, k, v, new_meta.x, h, H, new_meta.y);
        } else {
            fetch(next[0], vk);
            fetch(next[1], vk + 1024);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        update<false>(q, slots[step & 1], nullptr, nullptr, nullptr, 0, pages, meta[step].y, mx, den,
                      out);
    }
    // One additional 16 KiB buffer holds the low BF16 part of V.
    uint4 *low = mem + 4096;
    for (int step = 0; step < parts; step++) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        fetch(low, vk + step * 3072 + 2048);
        asm volatile("cp.async.commit_group;" ::: "memory");
        Slot &next = slots[1 - ((count + step) & 1)];
        if (step + 1 < parts) {
            fetch(next[0], vk + (step + 1) * 3072);
            fetch(next[1], vk + (step + 1) * 3072 + 1024);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        update<true>(q, slots[(count + step) & 1], low, ls, mask + b * pages, step, pages, 0, mx, den,
                     out);
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
#pragma unroll
        for (int n = 0; n < 16; n++) {
            float a = tailops::divide(out[n].x[2 * r], den[r]);
            float b = tailops::divide(out[n].x[2 * r + 1], den[r]);
            int idx = ((row + 8 * r) * H + h) * 128 + n * 8 + 2 * pair;
            *reinterpret_cast<unsigned *>(dst + idx) = pairbf(a, b);
        }
    }
}

extern "C" int online_scan(const int *flags, const bf *q, const bf *k, const bf *v, const int *ids,
                           const bool *mask, const int *starts, const int *lengths, const float *ls,
                           const uint4 *vk, bf *dst, int h, int t, int p, int c, cudaStream_t stream) {
    constexpr int memsize = 81920;
    cudaError_t e = cudaFuncSetAttribute(replay, cudaFuncAttributeMaxDynamicSharedMemorySize, memsize);
    if (e != cudaSuccess)
        return e;
    replay<<<dim3(t, h), 128, memsize, stream>>>(flags, q, k, v, ids, mask, starts, lengths, ls, vk,
                                                 dst, p, c);
    return cudaGetLastError();
}
} // namespace online_retry
