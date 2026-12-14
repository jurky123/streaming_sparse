// Inference-only helpers for 24/40-head transfer models on SM80.
// FP32 expression order and the BF16 storage points match the source operators.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include "page_features.cuh"
#include "short_tail.cuh"
#include "history_tail.cuh"
#include "joint_risk.cuh"
#include "page_rank.cuh"

namespace risk_probes_impl {
using bf = __nv_bfloat16;
__global__ void probes(const bf *Q, const long long *IX, bf *OUT, float *Q2, float *QN, int n, int st,
                       int sh) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, h = blockIdx.y;
    int l = threadIdx.x % 32;
    if (row >= n)
        return;
    int i = h * n + row;
    const bf *src = Q + h * sh + IX[row] * st;
    float ss = 0;
#pragma unroll
    for (int d = 0; d < 4; d++) {
        bf x = src[d * 32 + l];
        OUT[i * 128 + d * 32 + l] = x;
        float sq = __bfloat162float(x) * __bfloat162float(x);
        ss += sq;
#pragma unroll
        for (int r = 1; r < 16; r *= 2)
            sq += __shfl_xor_sync(0xffffffff, sq, r);
        if ((l & 15) == 0)
            Q2[i * 8 + d * 2 + l / 16] = sq * (1.f / 128.f);
    }
#pragma unroll
    for (int r = 1; r < 32; r *= 2)
        ss += __shfl_xor_sync(0xffffffff, ss, r);
    if (!l)
        QN[i] = __fsqrt_rn(ss) * 0.08838834764831845f;
}
extern "C" int risk_probes(const bf *q, const long long *ix, bf *out, float *q2, float *qn, int n,
                           int heads, int st, int sh, cudaStream_t stream) {
    probes<<<dim3((n + 3) / 4, heads), 128, 0, stream>>>(q, ix, out, q2, qn, n, st, sh);
    return cudaGetLastError();
}

// A four-lane group reads four rows of 32 dimensions from one probe.
// Pair adjacent dimensions locally before the XOR steps, in scalar order.
struct alignas(16) Vector {
    bf x[8];
};
__device__ __forceinline__ float sum8(const float *x) {
    return ((x[0] + x[1]) + (x[2] + x[3])) + ((x[4] + x[5]) + (x[6] + x[7]));
}
__global__ void vec_probes(const bf *Q, const long long *IX, bf *OUT, float *Q2, float *QN, int n,
                           int st, int sh) {
    int row = (blockIdx.y * blockDim.x + threadIdx.x) / 4, h = blockIdx.x;
    if (row >= n)
        return;
    int l = threadIdx.x % 4, i = h * n + row;
    const Vector *src = reinterpret_cast<const Vector *>(Q + h * sh + IX[row] * st);
    float ss[8] = {};
#pragma unroll
    for (int d = 0; d < 4; d++) {
        Vector vec = src[d * 4 + l];
        reinterpret_cast<Vector *>(OUT)[i * 16 + d * 4 + l] = vec;
        float sq[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float x = __bfloat162float(vec.x[j]);
            sq[j] = x * x;
            ss[j] += sq[j];
        }
        float s = sum8(sq);
        s += __shfl_xor_sync(0xffffffff, s, 1);
        if (!(l & 1))
            Q2[i * 8 + d * 2 + l / 2] = s * (1.f / 128.f);
    }
    float s = sum8(ss);
    s += __shfl_xor_sync(0xffffffff, s, 1);
    s += __shfl_xor_sync(0xffffffff, s, 2);
    if (!l)
        QN[i] = __fsqrt_rn(s) * 0.08838834764831845f;
}
extern "C" int vector_probes(const bf *q, const long long *ix, bf *out, float *q2, float *qn, int n,
                             int heads, int st, int sh, cudaStream_t stream) {
    vec_probes<<<dim3(heads, (n + 31) / 32), 128, 0, stream>>>(q, ix, out, q2, qn, n, st, sh);
    return cudaGetLastError();
}
} // namespace risk_probes_impl
namespace reader_features_impl {
using bf = __nv_bfloat16;
template <int WIDTH, int LANES = (WIDTH < 32 ? 16 : 32)>
__device__ __forceinline__ void norm(const bf *x, float *out, int l) {
    constexpr int steps = (WIDTH + LANES - 1) / LANES;
    constexpr int vec = WIDTH > 128 ? 4 : 1;
    constexpr int groups = steps / vec;
    float acc[vec] = {}, values[steps];
#pragma unroll
    for (int i = 0; i < groups; i++) {
#pragma unroll
        for (int j = 0; j < vec; j++) {
            int k = (i * LANES + l) * vec + j;
            float v = k < WIDTH ? __bfloat162float(x[k]) : 0.f;
            values[i * vec + j] = v;
            acc[j] += v * v;
        }
    }
    float z = acc[0];
#pragma unroll
    for (int j = 1; j < vec; j++)
        z += acc[j];
#pragma unroll
    for (int j = 1; j < LANES; j *= 2)
        z += __shfl_xor_sync(0xffffffff, z, j);
    if (LANES < 32)
        z = __shfl_sync(0xffffffff, z, 0);
    float den = __fsqrt_rn(z * (1.f / WIDTH)) + 1.e-4f;
#pragma unroll
    for (int i = 0; i < groups; i++) {
#pragma unroll
        for (int j = 0; j < vec; j++) {
            int k = (i * LANES + l) * vec + j;
            if (k < WIDTH)
                out[k] = __fdiv_rn(values[i * vec + j], den);
        }
    }
}
__global__ void pages(const bf *k, const bf *m, const bf *d, const bf *s, float *out, int n) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, l = threadIdx.x % 32;
    if (row >= n)
        return;
    out += row * 712;
    norm<512>(k + row * 512, out, l);
    norm<128>(m + row * 128, out + 512, l);
    norm<24>(d + row * 24, out + 640, l);
    norm<48>(s + row * 48, out + 664, l);
}
extern "C" int reader_features(const bf *k, const bf *m, const bf *d, const bf *s, float *out, int n,
                               cudaStream_t stream) {
    pages<<<(n + 3) / 4, 128, 0, stream>>>(k, m, d, s, out, n);
    return cudaGetLastError();
}
} // namespace reader_features_impl
namespace tail8_stats_impl {

using bf = __nv_bfloat16;
constexpr unsigned ALL = 0xffffffffu;

__device__ __forceinline__ float warp_sum(float v, int n = 32) {
#pragma unroll
    for (int i = 1; i < n; i <<= 1)
        v += __shfl_xor_sync(ALL, v, i);
    return v;
}

__global__ void stats8(const bf *K, const bf *V, const float *KM, const float *VM, const bf *PK,
                       const float *approx, bf *ST) {
    int h = blockIdx.x, l = threadIdx.x;
    K += h * 8192;
    V += h * 8192;
    KM += h * 128;
    VM += h * 128;
    PK += h * 512;
    approx += h * 512;
    ST += h * 48;
    float mag[8] = {}, dev[4] = {}, kn[4] = {}, vn[4] = {}, err = 0;
#pragma unroll
    for (int q = 0; q < 4; q++) {
        int d = l + 32 * q;
        float mk = KM[d], mv = VM[d];
        float x = mv - __bfloat162float(__float2bfloat16(mv));
        err += x * x;
        float part[4] = {};
        int vdim = 4 * l + q;
        float vm = VM[vdim];
#pragma unroll
        for (int t = 0; t < 8; t++) {
            float a = __bfloat162float(K[t * 128 + d]) - mk, b = __bfloat162float(V[t * 128 + d]);
            float e = __bfloat162float(V[t * 128 + vdim]) - vm;
            part[t % 4] += a * a;
            mag[t] += b * b;
            dev[q] += e * e;
        }
        float vk = warp_sum(((part[0] + part[1]) + part[2]) + part[3], 16);
        if ((l & 15) == 0)
            ST[q * 2 + l / 16] = __float2bfloat16(vk / 128.f);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float ka = __bfloat162float(PK[i * 128 + d]) - (i ? 0.f : mk);
            float va = approx[i * 128 + d] - (i ? 0.f : mv);
            kn[i] += ka * ka;
            vn[i] += va * va;
        }
    }
    float high = 0.f;
#pragma unroll
    for (int t = 0; t < 8; t++)
        high = fmaxf(high, warp_sum(mag[t]));
    float stdv = warp_sum(((dev[0] + dev[1]) + dev[2]) + dev[3]);
    err = warp_sum(err);
#pragma unroll
    for (int r = 0; r < 4; r++) {
        float k = warp_sum(kn[r]), v = warp_sum(vn[r]);
        if (!l) {
            ST[r * 12 + 8] = __float2bfloat16(sqrtf(k));
            ST[r * 12 + 9] = __float2bfloat16(sqrtf(v));
            ST[r * 12 + 10] = __float2bfloat16(r == 0 ? sqrtf(stdv * 0.125f) : 0.f);
            ST[r * 12 + 11] = __float2bfloat16(r == 0 ? sqrtf(err) : r == 1 ? sqrtf(high) : 0.f);
        }
    }
    if (l < 24)
        ST[(1 + l / 8) * 12 + l % 8] = __float2bfloat16(0);
}
extern "C" int tail8_stats(const bf *k, const bf *v, const float *km, const float *vm, const bf *pk,
                           const float *ap, bf *st, int h, cudaStream_t stream) {
    stats8<<<h, 32, 0, stream>>>(k, v, km, vm, pk, ap, st);
    return cudaGetLastError();
}
} // namespace tail8_stats_impl
// In the query-major schedule, neighboring CTAs read the same probes
// and adjacent page shards. Each CTA still computes one complete reduction.
static dim3 probe_grid(int rows, int shards, bool query_first) {
    return query_first ? dim3(1, shards, rows) : dim3(rows, shards);
}
namespace reader_states_impl {
// One warp handles both halves of a 64-page shard for a single probe.
// Keep coefficient encoding, FP32 reduction order, and candidate layout unchanged.
using bf2 = __nv_bfloat162;
constexpr unsigned full = 0xffffffff;

// For finite logits the max-shifted denominators are in [1, 64]. The
// large-divisor scaling in div.full is never needed for these softmaxes.
template <bool Bounded = false> __device__ __forceinline__ float divide(float x, float y) {
    float z;
    if constexpr (Bounded) {
        asm("rcp.approx.f32 %0,%1;" : "=f"(z) : "f"(y));
        return x * z;
    }
    asm("div.full.f32 %0,%1,%2;" : "=f"(z) : "f"(x), "f"(y));
    return z;
}
__device__ __forceinline__ float maximum(float a) {
#pragma unroll
    for (int i = 16; i > 0; i /= 2)
        a = fmaxf(a, __shfl_xor_sync(full, a, i));
    return a;
}
__device__ __forceinline__ float scalar_sum(float a) {
#pragma unroll
    for (int i = 16; i > 0; i /= 2)
        a += __shfl_xor_sync(full, a, i);
    return a;
}
__device__ __forceinline__ float vector_sum(float a) {
    a += __shfl_xor_sync(full, a, 4);
    a += __shfl_xor_sync(full, a, 2);
    a += __shfl_xor_sync(full, a, 1);
    a += __shfl_xor_sync(full, a, 16);
    return a + __shfl_xor_sync(full, a, 8);
}

struct Pair {
    float x, y;
    __device__ Pair(float x = 0.f, float y = 0.f) : x(x), y(y) {}
    __device__ Pair(const bf2 &v) : Pair(__bfloat1622float2(v)) {}
    __device__ Pair(const float2 &v) : x(v.x), y(v.y) {}
    __device__ Pair operator+(Pair b) const { return {x + b.x, y + b.y}; }
    __device__ Pair operator*(Pair b) const { return {x * b.x, y * b.y}; }
    __device__ Pair operator*(float b) const { return {x * b, y * b}; }
};
template <bool Bounded = false> __device__ __forceinline__ float softmax_shard(Pair &a) {
    float mx = maximum(fmaxf(a.x, a.y));
    a.x = expf(a.x - mx);
    a.y = expf(a.y - mx);
    float den = scalar_sum(a.x) + scalar_sum(a.y);
    a.x = divide<Bounded>(a.x, den);
    a.y = divide<Bounded>(a.y, den);
    return mx + logf(den);
}
template <bool Bounded = false>
__device__ __forceinline__ float mass(float4 z, float &c0, float &c1, float &c2) {
    float zm = fmaxf(fmaxf(z.x, z.y), fmaxf(z.z, z.w));
    float x = expf(z.x - zm), y = expf(z.y - zm), s = expf(z.z - zm), t = expf(z.w - zm);
    float lm = logf((x + y) + (s + t)) + zm;
    float tot = x + y + s + t;
    x = divide<Bounded>(x, tot);
    y = divide<Bounded>(y, tot);
    s = divide<Bounded>(s, tot);
    t = divide<Bounded>(t, tot);
    c0 = x + y - s - t;
    c1 = x - y + s - t;
    c2 = x - y - s + t;
    return isinf(zm) ? zm : lm;
}
#ifndef INNER
#define INNER 16
#endif
// A lane keeps one of two sums and passes the other to its XOR partner.
// Fold page bits in exactly the same order as vector_sum.
template <int N, int Bit = 0, int End = 5>
__device__ __forceinline__ float fold_sum(float *v, int l) {
    if constexpr (Bit >= End)
        return v[0];
    else {
        constexpr int step = Bit == 0 ? 4 : Bit == 1 ? 2 : Bit == 2 ? 1 : Bit == 3 ? 16 : 8;
        if constexpr (N > 1) {
#pragma unroll
            for (int i = 0; i < N / 2; i++) {
                float a = v[2 * i], b = v[2 * i + 1];
                float keep = (l & step) ? b : a;
                float give = (l & step) ? a : b;
                v[i] = keep + __shfl_xor_sync(full, give, step);
            }
            return fold_sum<N / 2, Bit + 1, End>(v, l);
        } else {
            v[0] += __shfl_xor_sync(full, v[0], step);
            return fold_sum<1, Bit + 1, End>(v, l);
        }
    }
}
template <bool Fold>
__global__ void states(const float *__restrict__ U, const bf2 *__restrict__ coef,
                       const float2 *__restrict__ basis, const float4 *__restrict__ Z,
                       const bool *__restrict__ mask, const int *__restrict__ map,
                       float *__restrict__ output, float *__restrict__ logs,
                       float *__restrict__ candidates, int T, int M, int P, int K, int NS, int gap) {
    int row = ((blockIdx.x + blockIdx.z) * blockDim.x + threadIdx.x) / 32;
    int shard = blockIdx.y;
    int lane = threadIdx.x & 31;
    int b = row / M, head = b / T;
    int p = shard * 64 + lane;
    int batch = head * NS + shard;
    const bf2 *co = coef + batch * 117 * 32 + lane;
    const float2 *bc = basis + batch * 64 * 32 + lane;
    const float *u = U + row * 8;
    Pair f[4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float v = u[j];
#pragma unroll
        for (int n = 0; n < 4; ++n)
            f[n] = f[n] + Pair(co[(85 + 4 * j + n) * 32]) * v;
    }
#pragma unroll
    for (int n = 0; n < 4; ++n)
        f[n] = Pair(tanhf(f[n].x), tanhf(f[n].y));
    Pair beta = f[0] * Pair(co[33 * 32]) + f[1] * Pair(co[50 * 32]);
    beta = beta + f[2] * Pair(co[67 * 32]);
    beta = beta + f[3] * Pair(co[84 * 32]);
    beta = beta + Pair(co[16 * 32]);
    Pair c0, c1, c2, lm;
    Z += head * gap;
    float4 first = p < P ? Z[row * P + p] : make_float4(0, 0, 0, 0);
    float4 second = p + 32 < P ? Z[row * P + p + 32] : make_float4(0, 0, 0, 0);
    lm.x = mass(first, c0.x, c1.x, c2.x);
    lm.y = mass(second, c0.y, c1.y, c2.y);
    if (p >= P)
        lm.x = -CUDART_INF_F;
    if (p + 32 >= P)
        lm.y = -CUDART_INF_F;
    bool sel0 = p < P && mask[b * P + p], sel1 = p + 32 < P && mask[b * P + p + 32];
    int slot0 = p < P ? map[b * P + p] : -1, slot1 = p + 32 < P ? map[b * P + p + 32] : -1;
    Pair wt = lm + beta;
    Pair wc(sel0 ? wt.x : lm.x, sel1 ? wt.y : lm.y);
    float lc = softmax_shard(wc), lt = softmax_shard(wt);
    int off = row * NS + shard;
    if (!lane) {
        logs[2 * off] = lc;
        logs[2 * off + 1] = lt;
    }
    float *left = candidates + (row * K + max(slot0, 0)) * 34,
          *right = candidates + (row * K + max(slot1, 0)) * 34;
    if (slot0 >= 0)
        *reinterpret_cast<float2 *>(left) = make_float2(lm.x, beta.x);
    if (slot1 >= 0)
        *reinterpret_cast<float2 *>(right) = make_float2(lm.y, beta.y);
    constexpr int inner_unroll = INNER;
    float result = 0;
    float panel[16];
    int rank =
        ((lane & 4) >> 2) | (lane & 2) | ((lane & 1) << 2) | ((lane & 16) >> 1) | ((lane & 8) << 1);
    float a0, b0, c00, d0;

#pragma unroll inner_unroll
    for (int d = 0; d < 16; ++d) {
        const bf2 *cb = co + d * 32;
        Pair rp = f[0] * Pair(cb[17 * 32]) + f[1] * Pair(cb[34 * 32]);
        rp = rp + f[2] * Pair(cb[51 * 32]);
        rp = rp + f[3] * Pair(cb[68 * 32]);
        rp = rp + Pair(cb[0]);
        const float2 *db = bc + d * 32;
        Pair center = c0 * Pair(db[16 * 32]) + c1 * Pair(db[32 * 32]);
        center = center + c2 * Pair(db[48 * 32]) + Pair(db[0]);
        if ((d & 1) == 0) {
            a0 = center.x;
            b0 = rp.x;
            c00 = center.y;
            d0 = rp.y;
        } else {
            if (slot0 >= 0) {
                *reinterpret_cast<float2 *>(left + 1 + d) = make_float2(a0, center.x);
                *reinterpret_cast<float2 *>(left + 17 + d) = make_float2(b0, rp.x);
            }
            if (slot1 >= 0) {
                *reinterpret_cast<float2 *>(right + 1 + d) = make_float2(c00, center.y);
                *reinterpret_cast<float2 *>(right + 17 + d) = make_float2(d0, rp.y);
            }
        }
        Pair curr = center + Pair(sel0 ? rp.x : 0.f, sel1 ? rp.y : 0.f);
        Pair a = wc * curr, bp = wt * (center + rp);
        if constexpr (Fold) {
            panel[d % 8] = a.x + a.y;
            panel[8 + d % 8] = bp.x + bp.y;
            if (d % 8 == 7) {
                float x = fold_sum<16>(panel, lane);
                if (rank / 16 == d / 8)
                    result = x;
            }
        } else {
            float h = vector_sum(a.x + a.y), t = vector_sum(bp.x + bp.y);
            result = lane == d ? h : lane == 16 + d ? t : result;
        }
    }
    int index = Fold ? (rank % 8 + 16 * ((rank / 8) % 2) + 8 * (rank / 16)) : lane;
    output[off * 32 + index] = result;
}
extern "C" int reader_states(const float *u, const bf2 *co, const float2 *bc, const float4 *z,
                             const bool *mask, const int *map, float *out, float *logs, float *cand,
                             int H, int T, int M, int P, int K, int NS, int warps, int gap,
                             int query_first, int fold, cudaStream_t stream) {
    if (fold)
        states<true><<<probe_grid(H * T * M / warps, NS, query_first), warps * 32, 0, stream>>>(
            u, co, bc, z, mask, map, out, logs, cand, T, M, P, K, NS, gap);
    else
        states<false><<<probe_grid(H * T * M / warps, NS, query_first), warps * 32, 0, stream>>>(
            u, co, bc, z, mask, map, out, logs, cand, T, M, P, K, NS, gap);
    return cudaGetLastError();
}
} // namespace reader_states_impl

namespace risk_columns_impl {
using bf = __nv_bfloat16;
constexpr unsigned ALL = ~0u;
constexpr float scale = .08838834764831845f;

__device__ __forceinline__ float ex(float x) {
    float y;
    asm("ex2.approx.f32 %0,%1;" : "=f"(y) : "f"(x * 1.4426950408889634f));
    return y;
}
__device__ __forceinline__ float divide(float x, float y) {
    float z;
    asm("div.full.f32 %0,%1,%2;" : "=f"(z) : "f"(x), "f"(y));
    return z;
}
__device__ __forceinline__ float root(float x) {
    float z;
    asm("sqrt.approx.ftz.f32 %0,%1;" : "=f"(z) : "f"(x));
    return z;
}
__device__ __forceinline__ float4 scaled(float4 x, float4 b) {
    return make_float4(x.x * scale + b.x, x.y * scale + b.y, x.z * scale + b.z, x.w * scale + b.w);
}
__device__ __forceinline__ float4 normalized(float4 x, float m) {
    return make_float4(ex(x.x - m), ex(x.y - m), ex(x.z - m), ex(x.w - m));
}
__device__ __forceinline__ float add(float4 x) { return ((x.x + x.y) + x.z) + x.w; }
__device__ __forceinline__ float4 vload(const bf *s) {
    using vbf = __nv_bfloat162;
    auto b = reinterpret_cast<const vbf *>(s);
    float2 l = __bfloat1622float2(b[0]), r = __bfloat1622float2(b[1]);
    return make_float4(l.x, l.y, r.x, r.y);
}
template <int BP, bool RAW>
__global__ void
risk(const float *__restrict__ Q2, const float *__restrict__ QN, const float4 *__restrict__ Z,
     const float2 *__restrict__ Norm, const bf *__restrict__ ST, const float *__restrict__ TH,
     const float *__restrict__ C, float *__restrict__ OUT, const float4 *__restrict__ FRAC,
     const float4 *__restrict__ LS, int T, int P, int LAST) {
    int b = blockIdx.x + blockIdx.z, h = b / T, l = threadIdx.x % 32;
    // The lane's low bits select a page. Reduce over the 16 probes in
    // the same binary tree, first in registers then across the warp.
    constexpr int M = 32 / BP, items = 16 / M;
    int p = (blockIdx.y * (blockDim.x / 32) + threadIdx.x / 32) * BP + l % BP;
    bool valid = p < P;
    p = min(p, P - 1);
    int count = b % T == T - 1 ? LAST : 16;
    Z += b * 16 * P;
    OUT += b * P;
    TH += h * 4;
    C += h * P;
    ST += h * P * 12 * 4;
    Q2 += b * 16 * 8;
    QN += b * 16;
    Norm += b * 16;
    float scores[items];
#pragma unroll
    for (int i = 0; i < items; ++i) {
        int m = l / BP + i * M;
        float4 logits = Z[m * P + p], frac = FRAC[p];
        if constexpr (RAW)
            logits = scaled(logits, LS[p]);
        float2 norm = Norm[m];
        float4 expv = normalized(logits, norm.x);
        float4 var = make_float4(0, 0, 0, 0);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float4 s = vload(ST + (j * P + p) * 4);
            float q = Q2[m * 8 + j];
            var.x = __fmaf_rn(s.x, q, var.x);
            var.y = __fmaf_rn(s.y, q, var.y);
            var.z = __fmaf_rn(s.z, q, var.z);
            var.w = __fmaf_rn(s.w, q, var.w);
        }
        float4 st8 = vload(ST + (8 * P + p) * 4), st9 = vload(ST + (9 * P + p) * 4),
               st10 = vload(ST + (10 * P + p) * 4);
        float mu = __bfloat162float(ST[(11 * P + p) * 4]);
        float4 prob = make_float4(divide(expv.x, norm.y), divide(expv.y, norm.y), divide(expv.z, norm.y),
                                  divide(expv.w, norm.y));
        float alpha = add(prob);
        float f0 = 0, f1 = 0, f2 = 0, f3 = 0;
#define ACCUM(R)                                                                                        \
    {                                                                                                   \
        float u = fmaxf(0.f, var.R), beta = QN[m] * st8.R;                                              \
        f0 += fabsf(prob.R - alpha * frac.R) * st9.R;                                                   \
        f1 += prob.R * root(u) * st10.R;                                                                \
        f2 += prob.R * beta;                                                                            \
        f3 += prob.R * (u + beta * beta);                                                               \
    }
        ACCUM(x)
        ACCUM(y)
        ACCUM(z)
        ACCUM(w)
#undef ACCUM
            float value =
                (((alpha * mu + f0) * TH[0] + f1 * TH[1]) + (C[p] * f2) * TH[2]) + (C[p] * f3) * TH[3];

        scores[i] = m < count ? value : 0.f;
    }
#pragma unroll
    for (int j = items / 2; j; j /= 2) {
#pragma unroll
        for (int i = 0; i < j; i++)
            scores[i] += scores[i + j];
    }
    float result = scores[0];
#pragma unroll
    for (int j = 16; j >= BP; j /= 2)
        result += __shfl_xor_sync(ALL, result, j);
    if (valid && l < BP)
        OUT[p] = divide(result, float(count));
}
extern "C" int risk_columns(const float *q2, const float *qn, float4 *z, const float2 *norm,
                            const bf *st, const float *th, const float *c, float *out,
                            const float4 *frac, const float4 *bias, int h, int t, int p, int last,
                            int raw, int query_first, cudaStream_t stream) {
    int bp = raw ? (h == 40 ? 8 : 32) : 16;
    int warps = 2;
    dim3 grid = probe_grid(h * t, (p + bp * warps - 1) / (bp * warps), query_first);

    if (!raw)
        risk<16, false>
            <<<grid, warps * 32, 0, stream>>>(q2, qn, z, norm, st, th, c, out, frac, bias, t, p, last);
    else if (bp == 8)
        risk<8, true>
            <<<grid, warps * 32, 0, stream>>>(q2, qn, z, norm, st, th, c, out, frac, bias, t, p, last);
    else
        risk<32, true>
            <<<grid, warps * 32, 0, stream>>>(q2, qn, z, norm, st, th, c, out, frac, bias, t, p, last);
    return cudaGetLastError();
}

template <bool Max> __device__ __forceinline__ float reduce(float x, int half = 16) {
#pragma unroll
    for (int n = half; n; n >>= 1) {
        float y = __shfl_xor_sync(__activemask(), x, n);
        x = Max ? fmaxf(x, y) : x + y;
    }
    return x;
}
__device__ __forceinline__ float peak(float4 x) { return fmaxf(fmaxf(x.x, x.y), fmaxf(x.z, x.w)); }

// Logits are used once in non-Reader layers. Preserve the original reduction
// over 16 warps, combining their partial sums in registers before shared memory.
template <int W, bool Prescaled = false>
__global__ void scaled_norm(const float4 *__restrict__ Z, const float4 *__restrict__ LS,
                            float2 *__restrict__ N, int P) {
    constexpr int V = 16 / W;
    constexpr int stride = W * 32;
    int row = blockIdx.x, tid = threadIdx.x, w = tid / 32, l = tid % 32;
    __shared__ float warp[16];
    Z += row * P;
    float4 x[V], extra;
    float mx = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < V; i++) {
        int p = tid + i * stride;
        if (p < P) {
            float4 v = Prescaled ? Z[p] : scaled(Z[p], LS[p]);

            mx = fmaxf(mx, peak(v));
            x[i] = v;
        } else
            x[i] = make_float4(-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F);
    }
    if (tid + 512 < P) {
        float4 v = Prescaled ? Z[tid + 512] : scaled(Z[tid + 512], LS[tid + 512]);

        mx = fmaxf(mx, peak(v));
        extra = v;
    }
    mx = reduce<true>(mx);
    if (!l)
        warp[w] = mx;
    __syncthreads();
    mx = reduce<true>(warp[l % W], W / 2);
    __syncthreads();
    float den[V];
#pragma unroll
    for (int i = 0; i < V; i++) {
        float4 v = normalized(x[i], mx);
        float a = add(v);
        if (!i && tid + 512 < P) {
            float4 b = normalized(extra, mx);
            a = (((a + b.x) + b.y) + b.z) + b.w;
        }
        den[i] = reduce<false>(a);
    }
#pragma unroll
    for (int s = V / 2; s; s /= 2) {
#pragma unroll
        for (int i = 0; i < s; i++)
            den[i] += den[i + s];
    }
    if (!l)
        warp[w] = den[0];
    __syncthreads();
    if (!w) {
        float total = reduce<false>(warp[l % W], W / 2);
        if (!tid)
            N[row] = make_float2(mx, total);
    }
}

extern "C" int risk_norm(const float4 *z, const float4 *bias, float2 *out, int n, int p, int heads,
                         cudaStream_t stream) {
    if (heads == 24)
        scaled_norm<2><<<n, 64, 0, stream>>>(z, bias, out, p);
    else
        scaled_norm<4><<<n, 128, 0, stream>>>(z, bias, out, p);
    return cudaGetLastError();
}

extern "C" int ready_norm(const float4 *z, float2 *out, int n, int p, cudaStream_t stream) {
    scaled_norm<8, true><<<n, 256, 0, stream>>>(z, nullptr, out, p);
    return cudaGetLastError();
}
} // namespace risk_columns_impl

namespace exact_states_impl {
using bf2 = __nv_bfloat162;
constexpr unsigned full = 0xffffffff;
// The slow path uses a 128-page shard and two exclusion backgrounds.
__device__ __forceinline__ double first32(double x) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        x += __shfl_xor_sync(full, x, d);
    return x;
}
__device__ __forceinline__ double sum4(const double *a) {
    return (first32(a[0]) + first32(a[2])) + (first32(a[1]) + first32(a[3]));
}
__device__ __forceinline__ double vector(double *a) {
    // Vector and scalar reductions in the original 128-page kernel use
    // different trees. Keep both orders to reproduce the FP64 fallback.
    double x = a[0] + a[2], y = a[1] + a[3];
#pragma unroll
    for (int i = 4; i > 0; i >>= 1) {
        x += __shfl_xor_sync(full, x, i);
        y += __shfl_xor_sync(full, y, i);
    }
    x += y;
    x += __shfl_xor_sync(full, x, 16);
    return x + __shfl_xor_sync(full, x, 8);
}
__device__ __forceinline__ float offset_bf(const bf2 *p, int i, int other) {
    float2 v = __bfloat1622float2(p[i * 32]);
    return other ? v.y : v.x;
}
__device__ __forceinline__ double offset_f(const float2 *p, int i, int other) {
    float2 v = p[i * 32];
    return other ? v.y : v.x;
}
__device__ __forceinline__ void response(const float4 &z, double &c0, double &c1, double &c2) {
    double m = fmaxf(fmaxf(z.x, z.y), fmaxf(z.z, z.w));
    double x = exp(double(z.x) - m), y = exp(double(z.y) - m), s = exp(double(z.z) - m),
           t = exp(double(z.w) - m);
    double den = ((x + y) + s) + t;
    x /= den;
    y /= den;
    s /= den;
    t /= den;
    c0 = x + y - s - t;
    c1 = x - y + s - t;
    c2 = x - y - s + t;
}
__device__ __forceinline__ double normalize4(double *weights, double &mx) {
    mx = fmax(fmax(weights[0], weights[1]), fmax(weights[2], weights[3]));
#pragma unroll
    for (int i = 16; i > 0; i >>= 1)
        mx = fmax(mx, __shfl_xor_sync(full, mx, i));
    double shift = mx == -CUDART_INF ? 0 : mx;
#pragma unroll
    for (int j = 0; j < 4; j++)
        weights[j] = exp(weights[j] - shift);
    double den = sum4(weights);
#pragma unroll
    for (int j = 0; j < 4; j++)
        weights[j] /= (den > 0. ? den : 1.);
    return den > 0 ? mx + log(den) : -CUDART_INF;
}

// The short retry needs the same two background log masses but only
// two vector reductions. Use partition-major endpoints for contiguous reads.
template <bool Short>
__global__ void
precise(const float *__restrict__ U, const bf2 *__restrict__ coef, const float2 *__restrict__ basis,
        const float4 *__restrict__ Z, const float *__restrict__ LM, const bool *__restrict__ mask,
        const int *__restrict__ map, double *__restrict__ out, double *__restrict__ logs,
        double *__restrict__ candidates, int T, int M, int P, int K, int split, int NS) {
    int row = ((blockIdx.x + blockIdx.z) * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x & 31;
    int shard = blockIdx.y;
    int rows = gridDim.x * gridDim.z * blockDim.x / 32;
    int b = row / M, head = b / T;
    int off = row * NS + shard;
    const bf2 *co = coef + (head * NS + shard) * 2 * 117 * 32 + lane;
    const float2 *bc = basis + (head * NS + shard) * 2 * 64 * 32 + lane;
    const float *u = U + row * 8;
    int slot[4];
    float f[4][4] = {};
    double c0[4], c1[4], c2[4], wt[4], wc[4], b0[4], b1[4];
    bool sel[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int p = shard * 128 + lane + 32 * j;
        int l = j & 1;
        const bf2 *cb = co + (j / 2) * 117 * 32;
#pragma unroll
        for (int k = 0; k < 8; k++) {
#pragma unroll
            for (int a = 0; a < 4; a++)
                f[j][a] += u[k] * offset_bf(cb, 85 + k * 4 + a, l);
        }
#pragma unroll
        for (int k = 0; k < 4; k++)
            f[j][k] = tanhf(f[j][k]);
        float beta = f[j][0] * offset_bf(cb, 33, l) + f[j][1] * offset_bf(cb, 50, l);
        beta += f[j][2] * offset_bf(cb, 67, l);
        beta += f[j][3] * offset_bf(cb, 84, l);
        beta += offset_bf(cb, 16, l);
        response(p < P ? Z[row * P + p] : make_float4(0, 0, 0, 0), c0[j], c1[j], c2[j]);
        double lm = p < P ? LM[row * P + p] : -CUDART_INF;
        sel[j] = p < P && mask[b * P + p];
        slot[j] = p < P ? map[b * P + p] : -1;
        wt[j] = lm + beta;
        wc[j] = sel[j] ? wt[j] : lm;
        b0[j] = slot[j] >= 0 && slot[j] < split ? -CUDART_INF : wc[j];
        b1[j] = slot[j] >= split ? -CUDART_INF : wc[j];
        if (slot[j] >= 0) {
            int index = row * K + slot[j];
            if constexpr (Short)
                index = row * split + slot[j] + (slot[j] >= split ? (rows - 1) * split : 0);
            double *cp = candidates + index * 34;
            cp[0] = lm;
            cp[1] = beta;
        }
    }
    double mx, other;
    double lc = normalize4(wc, mx), lt = normalize4(wt, other);
    double l0 = normalize4(b0, other), l1 = normalize4(b1, other);
    if (!lane) {
        if constexpr (Short) {
            logs[off * 5] = lc;
            logs[off * 5 + 1] = lt;
            logs[off * 5 + 2] = l0;
            logs[off * 5 + 3] = l1;
            logs[off * 5 + 4] = mx;
        } else {
            logs[off * 8] = logs[off * 8 + 4] = lc;
            logs[off * 8 + 1] = logs[off * 8 + 5] = lt;
            logs[off * 8 + 2] = l0;
            logs[off * 8 + 6] = l1;
            logs[off * 8 + 3] = logs[off * 8 + 7] = mx;
        }
    }
    constexpr int unroll = Short ? 2 : 1;
#pragma unroll unroll
    for (int d = 0; d < 16; d++) {
        double mix[4], tar[4], bg0[4], bg1[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int l = j & 1;
            const bf2 *cb = co + (j / 2) * 117 * 32 + d * 32;
            const float2 *vb = bc + (j / 2) * 64 * 32 + d * 32;
            float rp = f[j][0] * offset_bf(cb, 17, l) + f[j][1] * offset_bf(cb, 34, l);
            rp += f[j][2] * offset_bf(cb, 51, l);
            rp += f[j][3] * offset_bf(cb, 68, l);
            rp += offset_bf(cb, 0, l);
            double center = c0[j] * offset_f(vb, 16, l) + c1[j] * offset_f(vb, 32, l);
            center += c2[j] * offset_f(vb, 48, l);
            center += offset_f(vb, 0, l);
            if (slot[j] >= 0) {
                int index = row * K + slot[j];
                if constexpr (Short)
                    index = row * split + slot[j] + (slot[j] >= split ? (rows - 1) * split : 0);
                double *cp = candidates + index * 34;
                cp[2 + d] = center;
                cp[18 + d] = rp;
            }
            double current = center + (sel[j] ? rp : 0.);
            mix[j] = wc[j] * current;
            tar[j] = wt[j] * (center + rp);
            if constexpr (!Short) {
                bg0[j] = b0[j] * current;
                bg1[j] = b1[j] * current;
            }
        }
        double h = vector(mix), t = vector(tar);
        if constexpr (Short) {
            if (!lane) {
                out[off * 32 + d] = h;
                out[off * 32 + 16 + d] = t;
            }
        } else {
            double r0 = vector(bg0), r1 = vector(bg1);
            if (!lane) {
                double *o = out + off * 96 + d;
                o[0] = o[48] = h;
                o[16] = o[64] = t;
                o[32] = r0;
                o[80] = r1;
            }
        }
    }
}
extern "C" int exact_states(const float *u, const bf2 *co, const float2 *bc, const float4 *z,
                            const float *lm, const bool *mask, const int *map, double *out,
                            double *logs, double *cand, int H, int T, int M, int P, int K,
                            int split, int NS, int warps, int query_first, cudaStream_t stream) {
    precise<false><<<probe_grid(H * T * M / warps, NS, query_first), warps * 32, 0, stream>>>(
        u, co, bc, z, lm, mask, map, out, logs, cand, T, M, P, K, split, NS);
    return cudaGetLastError();
}

extern "C" int short_states(const float *u, const bf2 *co, const float2 *bc, const float4 *z,
                            const float *lm, const bool *mask, const int *map, double *out,
                            double *logs, double *cand, int H, int T, int M, int P, int K,
                            int split, int NS, int warps, int query_first, cudaStream_t stream) {
    precise<true><<<probe_grid(H * T * M / warps, NS, query_first), warps * 32, 0, stream>>>(
        u, co, bc, z, lm, mask, map, out, logs, cand, T, M, P, K, split, NS);
    return cudaGetLastError();
}

} // namespace exact_states_impl

namespace pair_gains_impl {
constexpr int R = 4, A = 8;
constexpr int K = 48;
constexpr int pairs = R * A;
constexpr unsigned full = 0xffffffff;
__device__ __forceinline__ double reduce_cols(double x) {
    x += __shfl_xor_sync(full, x, 1);
    x += __shfl_xor_sync(full, x, 8);
    x += __shfl_xor_sync(full, x, 4);
    return x + __shfl_xor_sync(full, x, 2);
}
__device__ __forceinline__ double reduce_rows(double x) {
    x += __shfl_xor_sync(full, x, 2);
    x += __shfl_xor_sync(full, x, 1);
    x += __shfl_xor_sync(full, x, 8);
    return x + __shfl_xor_sync(full, x, 4);
}
__global__ void actions(const float *__restrict__ cand, const double *__restrict__ H,
                        const double *__restrict__ E, const double *__restrict__ mass,
                        double *__restrict__ out, int start) {
    int b = blockIdx.x;
    int r0 = blockIdx.y * R, a0 = blockIdx.z * A;
    int d = threadIdx.x % 16, m = threadIdx.x / 16;
    int i = b * 16 + m;
    int root = i * K + start;
    int n = gridDim.x * 16 * K;
    double h = H[i * 16 + d], error = E[i * 16 + d];
    // Each CTA scores a 4 by 8 panel, reusing the two endpoints.
    // Keep both reductions and the guard of _grouped_gains.
    double dr[R], x[R], y[R];
    __shared__ double tmp[pairs][16];
#pragma unroll
    for (int r = 0; r < R; r++) {
        int j = root + r0 + r;
        double er = mass[j];
        dr[r] = mass[n + j];
        x[r] = dr[r] * (double(cand[j * 34 + 2 + d]) - h);
        y[r] = er * double(cand[j * 34 + 18 + d]);
    }
#pragma unroll
    for (int a = 0; a < A; a++) {
        int j = root + 8 + a0 + a;
        double ea = mass[j], da = mass[n + j];
        double u = da * (double(cand[j * 34 + 2 + d]) - h) + ea * double(cand[j * 34 + 18 + d]);
#pragma unroll
        for (int r = 0; r < R; r++) {
            double den = (1. - dr[r]) + da;
            bool safe = den > 1.e-7 * (1. + fabs(da) + fabs(dr[r]));
            double delta = ((u - x[r]) - y[r]) / den;
            double gain = reduce_cols(2. * error * delta - delta * delta);
            if (!d)
                tmp[r * A + a][m] = safe ? gain : CUDART_NAN;
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < (pairs + 15) / 16; j++) {
        int slot = j * 16 + m;
        if (slot < pairs) {
            double res = reduce_rows(tmp[slot][d]);
            if (!d)
                out[b * 128 + (r0 + slot / A) * 16 + a0 + slot % A] = res * (1. / 16.);
        }
    }
}
extern "C" int pair_gains(const float *cand, const double *H, const double *E, const double *mass,
                          double *out, int n, int start, cudaStream_t stream) {
    actions<<<dim3(n, 8 / R, 16 / A), 256, 0, stream>>>(cand, H, E, mass, out, start);
    return cudaGetLastError();
}

} // namespace pair_gains_impl

namespace warp_gains_impl {
constexpr unsigned full = 0xffffffffu;
constexpr int RR = 8, AA = 16, DD = 16;
template <bool Rotate, bool Paired = false>
__global__ void lane(const float *__restrict__ cand, const double *__restrict__ H,
                     const double *__restrict__ E, const double *__restrict__ mass,
                     double *__restrict__ out, int start) {
    // One CTA covers 16 probes, 16 value dimensions and the whole 8 x 16 pool.
    constexpr int K = 48;
    int b = blockIdx.x;
    // The reference folds probes with XOR 2 first. Put these two
    // probes in a warp so the first sum needs no shared memory.
    int row = threadIdx.x / 16;
    int j0 = Paired ? (row & 12) | ((row & 1) << 1) | ((row & 2) >> 1) : row;
    int d = threadIdx.x % 16;
    constexpr int r0 = 0, a0 = 0;
    constexpr int N = RR * AA;
    // Rotate the action indices up front. At reduction j each lane now
    // keeps its even action and receives the matching odd action by XOR.
    int map = (d & 1) | ((d & 8) >> 2) | (d & 4) | ((d & 2) << 2);
    int perm = Rotate ? map : 0;
    __shared__ double sum[N][Paired ? 9 : Rotate ? 17 : 16];
    // Tiled states supply a contiguous block of 32 floats per endpoint.
    constexpr int stride = Rotate ? 32 : 34;
    constexpr int offset = Rotate ? 0 : 2;
    int count = gridDim.x * 16 * K;
    int base = (b * 16 + j0) * K + start;
    double h = H[(b * 16 + j0) * 16 + d], e = 2 * E[(b * 16 + j0) * 16 + d];
    double x[RR], y[RR], r[RR];
#pragma unroll
    for (int i = 0; i < RR; i++) {
        int u = base + r0 + (i ^ (perm & 7));
        r[i] = mass[count + u];
        x[i] = r[i] * (cand[u * stride + offset + d] - h);
        y[i] = mass[u] * cand[u * stride + offset + 16 + d];
        if constexpr (Paired)
            r[i] = 1. - r[i];
    }
#pragma unroll
    for (int aa = 0; aa < AA; aa += DD / RR) {
        int u = base + r0 + (d % RR);
        int v = base + 8 + a0 + aa + ((d % DD) / RR);
        double num = mass[count + v], rm = mass[count + u];
        // One validity test per action and probe. Sharing NaN on failure
        // preserves the original eight-head group's FP64 retry decision.
        double denominator = (1. - rm) + num;
        double q = __drcp_rn(denominator);
        if constexpr (Rotate) {
            bool valid = denominator > 1e-7 * (1. + fabs(num) + fabs(rm));
            q = valid ? q : CUDART_NAN;
        }
        double tmp[DD];
#pragma unroll
        for (int a = 0; a < DD / RR; a++) {
            int idx = base + 8 + a0 + aa + (a ^ (perm >> 3));
            double ea = mass[idx], da = mass[count + idx];
            double v0 = da * (double(cand[idx * stride + offset + d]) - h) + ea * double(cand[idx * stride + offset + 16 + d]);
#pragma unroll
            for (int i = 0; i < RR; i++) {
                int kk = a * RR + i;
                double den = (Paired ? r[i] : (1. - r[i])) + da;
                double f = (v0 - x[i]) - y[i];
                bool safe = Rotate || den > 1e-7 * (1. + fabs(da) + fabs(r[i]));
                // Share the FP64 reciprocal for this swap across its 16 values.
                // A fused remainder and a second rounding recover the quotient.
                double rcp = __shfl_sync(full, q, kk ^ perm, 16);
                double first = f * rcp;
                double rem = __fma_rn(-den, first, f);
                double delta = __fma_rn(rem, rcp, first);
                tmp[kk] = safe ? e * delta - delta * delta : CUDART_NAN;
            }
        }
        // Each lane reduces only its assigned actions. Keep the original
        // 1,8,4,2 order for values and the 2,1,8,4 order for probes.
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int bit = j == 0 ? 1 : j == 1 ? 8 : j == 2 ? 4 : 2;
#pragma unroll
            for (int i = 0; i < DD; i++) {
                if (i < DD >> (j + 1)) {
                    double a = tmp[2 * i], b = tmp[2 * i + 1];
                    if constexpr (Rotate)
                        tmp[i] = a + __shfl_xor_sync(full, b, bit);
                    else
                        tmp[i] = ((d & bit) ? b : a) + __shfl_xor_sync(full, (d & bit) ? a : b, bit);
                }
            }
            if (!(DD >> (j + 1)))
                tmp[0] += __shfl_xor_sync(full, tmp[0], bit);
        }
        if constexpr (Paired) {
            double two = tmp[0] + __shfl_xor_sync(full, tmp[0], 16);
            if (!(row & 1)) sum[aa * RR + d][row / 2] = two;
        } else {
            sum[(map % RR) * AA + aa + map / RR][j0] = tmp[0];
        }
    }
    __syncthreads();
    if constexpr (Paired) {
        // The 8 remaining lanes fold the old 1,8,4 bits as 1,4,2.
#pragma unroll
        for (int off = 0; off < N; off += 32) {
            int idx = off + threadIdx.x / 8, j = threadIdx.x % 8;
            int u = idx % 16;
            int action = (u & 1) | ((u & 8) >> 2) | (u & 4) | ((u & 2) << 2);
            int target = (action % RR) * AA + idx / DD * (DD / RR) + action / RR;
            double v = sum[idx][j];
            v += __shfl_xor_sync(full, v, 1);
            v += __shfl_xor_sync(full, v, 4);
            v += __shfl_xor_sync(full, v, 2);
            if (!j) out[b * N + target] = v * .0625;
        }
    } else {
#pragma unroll
        for (int i = 0; i < N; i += 16) {
            int idx = i + j0;
            if (idx < N) {
                double r = sum[idx][d];
                r += __shfl_xor_sync(full, r, 2);
                r += __shfl_xor_sync(full, r, 1);
                r += __shfl_xor_sync(full, r, 8);
                r += __shfl_xor_sync(full, r, 4);
                if (!d)
                    out[b * 128 + (r0 + idx / AA) * 16 + a0 + idx % AA] = r * .0625;
            }
        }
    }
}
extern "C" int warp_gains(const float *c, const double *h, const double *e, const double *m, double *out,
                          int n, int start, cudaStream_t stream) {
    lane<false><<<n, 256, 0, stream>>>(c, h, e, m, out, start);
    return cudaGetLastError();
}
extern "C" int rotated_gains(const float *c, const double *h, const double *e, const double *m,
                             double *out, int n, int start, cudaStream_t stream) {
    lane<true><<<n, 256, 0, stream>>>(c, h, e, m, out, start);
    return cudaGetLastError();
}
extern "C" int paired_gains(const float *c, const double *h, const double *e, const double *m,
                             double *out, int n, int start, cudaStream_t stream) {
    lane<true, true><<<n, 256, 0, stream>>>(c, h, e, m, out, start);
    return cudaGetLastError();
}
} // namespace warp_gains_impl

// Four-way FP32 logsumexp before the high-precision Reader retry.
namespace reader_log_mass {
__device__ __forceinline__ float lm4(float4 z) {
    float mx = fmaxf(fmaxf(z.x, z.y), fmaxf(z.z, z.w));
    if (isinf(mx))
        return mx;
    float x = expf(z.x - mx), y = expf(z.y - mx), a = expf(z.z - mx), b = expf(z.w - mx);
    return mx + logf((x + y) + (a + b));
}
__global__ void lse(const float4 *Z, float *L, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        L[i] = lm4(Z[i]);
}
extern "C" int lse4(const float4 *z, float *l, int n, cudaStream_t st) {
    lse<<<(n + 255) / 256, 256, 0, st>>>(z, l, n);
    return cudaGetLastError();
}
} // namespace reader_log_mass

#include "inline_tail.cuh"

#include "candidate_state.cuh"

#include "guarded_scores.cuh"
