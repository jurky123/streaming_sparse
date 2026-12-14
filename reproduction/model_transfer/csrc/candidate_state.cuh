// Full 16-probe Reader. One warp shares a 64-page coefficient panel
// between two adjacent probes. The candidate buffer starts with all FP32
// (log mass, beta) pairs, followed by the aligned 16+16 response vectors.
namespace reader_states_impl {
namespace tiled {
constexpr int B = 2, W = 4, UNROLL = 8;
template <int D> struct Probe {
    Pair f[4], c0, c1, c2, wc, wt;
    float4 *left, *right;
    float hold[2][2][4];
    float panel[D * 2], result;
};
// 14B has only six pages after page 511. The other lanes in this shard
// contribute -infinity to the maximum and zero to the FP32 sums.
template <bool Bounded> __device__ __forceinline__ float softmax8(float &a) {
    float mx = a;
#pragma unroll
    for (int offset = 4; offset; offset /= 2)
        mx = fmaxf(mx, __shfl_xor_sync(full, mx, offset));
    a = expf(a - mx);
    float sum = a;
#pragma unroll
    for (int offset = 4; offset; offset /= 2)
        sum += __shfl_xor_sync(full, sum, offset);
    a = divide<Bounded>(a, sum);
    return mx + logf(sum);
}

template <bool Narrow, bool Bounded = false>
__global__ void
states(const float *__restrict__ U, const bf2 *__restrict__ coef, const float2 *__restrict__ basis,
       const float4 *__restrict__ Z, const bool *__restrict__ mask, const int *__restrict__ map,
       float *__restrict__ output, float *__restrict__ logs, float *__restrict__ candidates, int T,
       int M, int P, int K, int NS, int gap) {
    constexpr int lanes = Narrow ? 8 : 32;
    int blockrow = ((blockIdx.x + blockIdx.z) * blockDim.x + threadIdx.x) / lanes * B;
    int shard = Narrow ? NS - 1 : blockIdx.y;
    int lane = threadIdx.x % lanes;
    int b = blockrow / M, head = b / T, p = shard * 64 + lane, batch = head * NS + shard;
    const bf2 *co = coef + batch * 117 * 32 + lane;
    const float2 *bc = basis + batch * 64 * 32 + lane;
    float4 uu[B][2];
    if constexpr (Bounded) {
#pragma unroll
        for (int i = 0; i < B; i++) {
            uu[i][0] = reinterpret_cast<const float4 *>(U)[(blockrow + i) * 2];
            uu[i][1] = reinterpret_cast<const float4 *>(U)[(blockrow + i) * 2 + 1];
        }
    }
    bool sel0 = p < P && mask[b * P + p], sel1 = !Narrow && p + 32 < P && mask[b * P + p + 32];
    int slot0 = p < P ? map[b * P + p] : -1,
        slot1 = !Narrow && p + 32 < P ? map[b * P + p + 32] : -1;
    Probe<W> s[B];
    Z += head * gap;
    int nslots = gridDim.x * gridDim.z * blockDim.x / lanes * B * K;
#pragma unroll
    for (int j = 0; j < 8; j++) {
#pragma unroll
        for (int n = 0; n < 4; n++) {
            Pair t(co[(85 + 4 * j + n) * 32]);
#pragma unroll
            for (int r = 0; r < B; r++)
                s[r].f[n] = s[r].f[n] + t * (Bounded ? reinterpret_cast<const float *>(uu[r])[j]
                                                     : U[(blockrow + r) * 8 + j]);
        }
    }
#pragma unroll
    for (int r = 0; r < B; r++) {
        int row = blockrow + r;
        auto &a = s[r];
        a.result = 0;
        auto &f = a.f;
#pragma unroll
        for (int n = 0; n < 4; n++)
            f[n] = Pair(tanhf(f[n].x), tanhf(f[n].y));
        Pair beta = f[0] * Pair(co[33 * 32]) + f[1] * Pair(co[50 * 32]);
        beta = beta + f[2] * Pair(co[67 * 32]);
        beta = beta + f[3] * Pair(co[84 * 32]);
        beta = beta + Pair(co[16 * 32]);
        Pair lm;
        float4 first = p < P ? Z[row * P + p] : make_float4(0, 0, 0, 0);
        float4 second = !Narrow && p + 32 < P ? Z[row * P + p + 32] : make_float4(0, 0, 0, 0);
        lm.x = mass<Bounded>(first, a.c0.x, a.c1.x, a.c2.x);
        lm.y = mass<Bounded>(second, a.c0.y, a.c1.y, a.c2.y);
        if (p >= P)
            lm.x = -CUDART_INF_F;
        if (p + 32 >= P)
            lm.y = -CUDART_INF_F;
        a.wt = lm + beta;
        a.wc = Pair(sel0 ? a.wt.x : lm.x, sel1 ? a.wt.y : lm.y);
        float lc, lt;
        if constexpr (Narrow) {
            lc = softmax8<Bounded>(a.wc.x);
            lt = softmax8<Bounded>(a.wt.x);
        } else {
            lc = softmax_shard<Bounded>(a.wc);
            lt = softmax_shard<Bounded>(a.wt);
        }
        int off = row * NS + shard;
        if (!lane) {
            logs[2 * off] = lc;
            logs[2 * off + 1] = lt;
        }
        int ix = row * K + max(slot0, 0), iy = row * K + max(slot1, 0);
        a.left = reinterpret_cast<float4 *>(candidates + 2 * nslots) + ix * 8;
        a.right = reinterpret_cast<float4 *>(candidates + 2 * nslots) + iy * 8;
        if (slot0 >= 0)
            reinterpret_cast<float2 *>(candidates)[ix] = make_float2(lm.x, beta.x);
        if (slot1 >= 0)
            reinterpret_cast<float2 *>(candidates)[iy] = make_float2(lm.y, beta.y);
    }
    int rank =
        ((lane & 4) >> 2) | (lane & 2) | ((lane & 1) << 2) | ((lane & 16) >> 1) | ((lane & 8) << 1);
#pragma unroll UNROLL
    for (int d = 0; d < 16; d++) {
        const bf2 *cb = co + 32 * d;
        const float2 *db = bc + 32 * d;
        Pair f0(cb[17 * 32]), f1(cb[34 * 32]), f2(cb[51 * 32]), f3(cb[68 * 32]), f4(cb[0]);
        Pair k0(db[16 * 32]), k1(db[32 * 32]), k2(db[48 * 32]), k3(db[0]);
#pragma unroll
        for (int r = 0; r < B; r++) {
            auto &a = s[r];
            auto &f = a.f;
            Pair rp = f[0] * f0 + f[1] * f1;
            rp = rp + f[2] * f2;
            rp = rp + f[3] * f3;
            rp = rp + f4;
            Pair center = a.c0 * k0 + a.c1 * k1;
            center = center + a.c2 * k2 + k3;
            a.hold[0][0][d & 3] = center.x;
            a.hold[0][1][d & 3] = rp.x;
            a.hold[1][0][d & 3] = center.y;
            a.hold[1][1][d & 3] = rp.y;
            if ((d & 3) == 3) {
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    if (slot0 >= 0)
                        a.left[i * 4 + d / 4] = make_float4(a.hold[0][i][0], a.hold[0][i][1],
                                                            a.hold[0][i][2], a.hold[0][i][3]);
                    if (slot1 >= 0)
                        a.right[i * 4 + d / 4] = make_float4(a.hold[1][i][0], a.hold[1][i][1],
                                                             a.hold[1][i][2], a.hold[1][i][3]);
                }
            }
            Pair est = center + rp;
            Pair curr(sel0 ? est.x : center.x, sel1 ? est.y : center.y);
            Pair va = a.wc * curr, vb = a.wt * est;
            a.panel[d % W] = Narrow ? va.x : va.x + va.y;
            a.panel[W + d % W] = Narrow ? vb.x : vb.x + vb.y;
            if (d % W == W - 1) {
                float v = fold_sum<W * 2, 0, Narrow ? 3 : 5>(a.panel, lane);
                if constexpr (Narrow) {
                    int col = rank % W + (rank / W) * 16 + d - (W - 1);
                    output[((blockrow + r) * NS + shard) * 32 + col] = v;
                } else if (rank / (2 * W) == d / W)
                    a.result = v;
            }
        }
    }
    if constexpr (Narrow)
        return;
    int index = rank % W + 16 * (rank / W % 2) + W * (rank / (2 * W));
#pragma unroll
    for (int r = 0; r < B; r++)
        output[((blockrow + r) * NS + shard) * 32 + index] = s[r].result;
}
extern "C" int tiled_states(const float *u, const bf2 *co, const float2 *bc, const float4 *z,
                            const bool *mask, const int *map, float *out, float *logs, float *cand,
                            int H, int T, int M, int P, int K, int NS, int warps, int gap,
                            int query_first, cudaStream_t stream) {
    states<false><<<probe_grid(H * T * M / (warps * B), NS, query_first), 32 * warps, 0, stream>>>(
        u, co, bc, z, mask, map, out, logs, cand, T, M, P, K, NS, gap);
    return cudaGetLastError();
}
extern "C" int narrow_states(const float *u, const bf2 *co, const float2 *bc, const float4 *z,
                             const bool *mask, const int *map, float *out, float *logs, float *cand,
                             int H, int T, int M, int P, int K, int NS, int warps, int gap,
                             int query_first, cudaStream_t stream) {
    // The packed tensor still uses all NS shards. The last six pages
    // are evaluated by groups of eight lanes in a separate grid.
    states<false>
        <<<probe_grid(H * T * M / (warps * B), NS - 1, query_first), 32 * warps, 0, stream>>>(
            u, co, bc, z, mask, map, out, logs, cand, T, M, P, K, NS, gap);
    states<true><<<H * T * M / (4 * warps * B), 32 * warps, 0, stream>>>(
        u, co, bc, z, mask, map, out, logs, cand, T, M, P, K, NS, gap);
    return cudaGetLastError();
}
extern "C" int shard_states(const float *u, const bf2 *co, const float2 *bc, const float4 *z,
                            const bool *mask, const int *map, float *out, float *logs, float *cand,
                            int H, int T, int M, int P, int K, int NS, int warps, int gap,
                            int query_first, int narrow, cudaStream_t stream) {
    states<false, true>
        <<<probe_grid(H * T * M / (warps * B), NS - narrow, query_first), 32 * warps, 0, stream>>>(
            u, co, bc, z, mask, map, out, logs, cand, T, M, P, K, NS, gap);
    if (narrow)
        states<true, true><<<H * T * M / (4 * warps * B), 32 * warps, 0, stream>>>(
            u, co, bc, z, mask, map, out, logs, cand, T, M, P, K, NS, gap);
    return cudaGetLastError();
}
} // namespace tiled
} // namespace reader_states_impl
