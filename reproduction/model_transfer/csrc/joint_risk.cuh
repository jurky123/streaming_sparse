// M16 Risk without a global probe-by-representative matrix. One CTA owns one
// head and query tile. The packed keys are also used by the final attention.
// Keep the original FP32 reduction tree (including the wrap at page 512).
#pragma once
namespace joint_risk_impl {
using bf = __nv_bfloat16;
constexpr unsigned ALL = 0xffffffffu;
struct Frag {
    float a, b, c, d;
};
__device__ __forceinline__ void mma(Frag &s, uint4 q, uint2 k) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(s.a), "+f"(s.b), "+f"(s.c), "+f"(s.d)
                 : "r"(q.x), "r"(q.y), "r"(q.z), "r"(q.w), "r"(k.x), "r"(k.y));
}
__device__ __forceinline__ float ex(float x) {
    float y;
    asm("ex2.approx.f32 %0,%1;" : "=f"(y) : "f"(x * 1.4426950408889634f));
    return y;
}
__device__ __forceinline__ float inv(float x) {
    float y;
    asm("rcp.approx.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float root(float x) {
    float y;
    asm("sqrt.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float4 stats(const bf *st, int p) {
    // Fetch all four BF16 statistics at once and expand their high words.
    uint2 x = reinterpret_cast<const uint2 *>(st)[p];
    return make_float4(__uint_as_float(x.x << 16), __uint_as_float(x.x & 0xffff0000u),
                       __uint_as_float(x.y << 16), __uint_as_float(x.y & 0xffff0000u));
}
__device__ __forceinline__ float add(float4 x) { return ((x.x + x.y) + x.z) + x.w; }
__device__ __forceinline__ float peak(float4 x) { return fmaxf(fmaxf(x.x, x.y), fmaxf(x.z, x.w)); }

template <bool Max> __device__ __forceinline__ float op(float a, float b) {
    return Max ? fmaxf(a, b) : a + b;
}
template <bool Max> __device__ __forceinline__ float reduce_warp(float (&a)[8]) {
    float u = op<Max>(op<Max>(a[0], a[4]), op<Max>(a[2], a[6]));
    float v = op<Max>(op<Max>(a[1], a[5]), op<Max>(a[3], a[7]));
#pragma unroll
    for (int b = 2; b >= 1; b /= 2) {
        u = op<Max>(u, __shfl_xor_sync(ALL, u, b));
        v = op<Max>(v, __shfl_xor_sync(ALL, v, b));
    }
    return op<Max>(u, v);
}
template <bool Max> __device__ __forceinline__ void merge(float *warp, float (&v)[2], int W) {
    int l = threadIdx.x % 32, w = threadIdx.x / 32;
    if (l % 4 == 0) {
        warp[l / 4 * 16 + w] = v[0];
        warp[(l / 4 + 8) * 16 + w] = v[1];
    }
    __syncthreads();
    if (threadIdx.x < 256) {
        float r = threadIdx.x % 16 < W ? warp[threadIdx.x] : (Max ? -CUDART_INF_F : 0.f);
#pragma unroll
        for (int offset = 8; offset > 0; offset /= 2)
            r = op<Max>(r, __shfl_xor_sync(ALL, r, offset));
        if (!(l % 16))
            warp[threadIdx.x] = Max ? r : inv(r);
    }
    __syncthreads();
    v[0] = warp[(l / 4) * 16];
    v[1] = warp[(l / 4 + 8) * 16];
}
// Padded stride keeps the eight different rows off the same banks.
// After a single barrier every group of four lanes reconstructs its
// normalizer with the same XOR 8,4,2,1 addition order as merge().
template <bool Max, int W>
__device__ __forceinline__ void local_merge(float *warp, float (&v)[2]) {
    int l = threadIdx.x % 32, w = threadIdx.x / 32, g = l / 4, z = l % 4;
    if (!z) {
        warp[g * 20 + w] = v[0];
        warp[(g + 8) * 20 + w] = v[1];
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < 2; r++) {
        const float *p = warp + (g + 8 * r) * 20;
        float a = op<Max>(p[z], p[z + 8]);
        float b = op<Max>(p[z + 4], z + 12 < W ? p[z + 12] : (Max ? -CUDART_INF_F : 0.f));
        float x = op<Max>(a, b);
        x = op<Max>(x, __shfl_xor_sync(ALL, x, 2));
        x = op<Max>(x, __shfl_xor_sync(ALL, x, 1));
        v[r] = Max ? x : inv(x);
    }
}
__device__ __forceinline__ float sc(float4 p, float4 frac, float4 var, float qn, float4 st8,
                                    float4 st9, float4 st10, float mu, float c, float4 theta) {
    float a = add(p), f0 = 0, f1 = 0, f2 = 0, f3 = 0;
#define GO(x)                                                                                      \
    {                                                                                              \
        float u = fmaxf(0.f, var.x), beta = qn * st8.x;                                            \
        f0 += fabsf(p.x - a * frac.x) * st9.x;                                                     \
        f1 += p.x * root(u) * st10.x;                                                              \
        f2 += p.x * beta;                                                                          \
        f3 += p.x * (u + beta * beta);                                                             \
    }
    GO(x)
        GO(y) GO(z) GO(w)
#undef GO
            return (((a * mu + f0) * theta.x + f1 * theta.y) + c * f2 * theta.z) +
        c * f3 * theta.w;
}
template <int P, bool Tail6>
__device__ __forceinline__ void evaluate(int row, int h, int p, bool tail, float4 first,
                                         float4 second, const float *den, const float *Q2,
                                         const float *QN, const bf *ST, const float4 *TH,
                                         const float *B, const float4 *FRAC, float *R) {
    int u = Tail6 ? p : min(p, P - 1), g = threadIdx.x % 32 / 4;
    float4 s8 = stats(ST, 8 * P + u), s9 = stats(ST, 9 * P + u), s10 = stats(ST, 10 * P + u);
    float mu = __bfloat162float(ST[(11 * P + u) * 4]);
    float sum = 0;
#pragma unroll
    for (int r = 0; r < 2; r++) {
        int m = row * 16 + g + 8 * r;
        float4 var = make_float4(0, 0, 0, 0);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float4 s = stats(ST, j * P + u);
            float q2 = Q2[m * 8 + j];
            var.x = __fmaf_rn(q2, s.x, var.x);
            var.y = __fmaf_rn(q2, s.y, var.y);
            var.z = __fmaf_rn(q2, s.z, var.z);
            var.w = __fmaf_rn(q2, s.w, var.w);
        }
        float4 a = r ? second : first;
        a = make_float4(a.x * den[r], a.y * den[r], a.z * den[r], a.w * den[r]);
        float temp = sc(a, FRAC[u], var, QN[m], s8, s9, s10, mu, B[h * P + u], TH[h]);
        if (!r || !tail)
            sum += temp;
    }
    sum += __shfl_xor_sync(ALL, sum, 16);
    sum += __shfl_xor_sync(ALL, sum, 8);
    sum += __shfl_xor_sync(ALL, sum, 4);
    // The fourth lane in a tail group reads a duplicate but must not publish it.
    if (!g && (Tail6 ? (p < 512 || threadIdx.x % 4 != 3) : p < P))
        R[row * P + p] = sum * (tail ? .125f : .0625f);
}

template <int P, int K_UNROLL, bool Local = false, bool SplitTail = false, bool Tail6 = false>
__global__
__launch_bounds__((Local && P == 441 ? 448 : 512), 1) void joint(const unsigned *__restrict__ Q, const uint4 *__restrict__ K,
                                     const float *__restrict__ Q2, const float *__restrict__ QN,
                                     const bf *__restrict__ ST, const float4 *__restrict__ TH,
                                     const float *__restrict__ B, const float4 *__restrict__ FRAC,
                                     const float4 *__restrict__ LS, float *__restrict__ R, int T) {
    static_assert(!Tail6 || (SplitTail && P == 518));
    constexpr bool extra_pages = P > 512;
    int b = blockIdx.x, h = blockIdx.y, w = threadIdx.x / 32, l = threadIdx.x % 32;
    int g = l / 4, z = l % 4, row = h * T + b;
    constexpr int W = extra_pages ? 16 : (P + 31) / 32, NT = (P + 15) / 16;
    __shared__ float block[Local ? 640 : 512];
    __shared__ float4 overflow[16][6];
    Frag score[16] = {};
    Q += row * 16 * 64 + g * 64 + z;
    // CausVid has six more pages than the 16 warps of the original
    // normalization. Assign them to the first warp before its reduction.
    if (extra_pages && w == 0) {
        Frag extra[4] = {};
#pragma unroll 4
        for (int k = 0; k < 8; k++) {
            uint4 q = make_uint4(Q[k * 8], Q[k * 8 + 512], Q[k * 8 + 4], Q[k * 8 + 516]);
#pragma unroll
            for (int n = 0; n < 2; n++) {
                uint4 kv = K[(h * NT + 32) * 1328 + k * 128 + n * 32 + l];
                mma(extra[2 * n], q, make_uint2(kv.x, kv.y));
                mma(extra[2 * n + 1], q, make_uint2(kv.z, kv.w));
            }
        }
        if (z < 3) {
#pragma unroll
            for (int i = 0; i < 2; i++) {
                int j = 2 * z + i;
                float4 b = LS[512 + j];
                Frag a = extra[2 * i], c = extra[2 * i + 1];
                float scale = 0.08838834764831845f;
                overflow[g][j] = make_float4(a.a * scale + b.x, a.b * scale + b.y,
                                             c.a * scale + b.z, c.b * scale + b.w);
                overflow[g + 8][j] = make_float4(a.c * scale + b.x, a.d * scale + b.y,
                                                 c.c * scale + b.z, c.d * scale + b.w);
            }
        }
        __syncwarp();
    }
#pragma unroll K_UNROLL
    for (int k = 0; k < 8; k++) {
        uint4 q = make_uint4(Q[k * 8], Q[k * 8 + 512], Q[k * 8 + 4], Q[k * 8 + 516]);
#pragma unroll
        for (int n = 0; n < 8; n++) {
            int tile = w * 2 + n / 4;
            int idx = ((h * NT + tile) * 1328) + k * 128 + (n % 4) * 32 + l;
            uint4 kv = tile < NT ? K[idx] : make_uint4(0, 0, 0, 0);
            mma(score[2 * n], q, make_uint2(kv.x, kv.y));
            mma(score[2 * n + 1], q, make_uint2(kv.z, kv.w));
        }
    }
    float4 tot[2][8];
    float mx[2] = {-CUDART_INF_F, -CUDART_INF_F}, den[2];
#pragma unroll
    for (int n = 0; n < 8; n++) {
        int p = w * 32 + (n / 2) * 8 + 2 * z + n % 2;
        float4 b = p < P ? LS[p] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        Frag a = score[2 * n], c = score[2 * n + 1];
        float scale = 0.08838834764831845f;
        tot[0][n] =
            make_float4(a.a * scale + b.x, a.b * scale + b.y, c.a * scale + b.z, c.b * scale + b.w);
        tot[1][n] =
            make_float4(a.c * scale + b.x, a.d * scale + b.y, c.c * scale + b.z, c.d * scale + b.w);
#pragma unroll
        for (int r = 0; r < 2; r++)
            mx[r] = fmaxf(mx[r], peak(tot[r][n]));
    }
    // For 518 pages each four-lane group already owns all six extra pages.
    // Include them before the same warp maximum, keeping the sum order below.
    if (SplitTail && w == 0 && z < 3) {
#pragma unroll
        for (int r = 0; r < 2; r++) {
            mx[r] = fmaxf(mx[r], peak(overflow[g + r * 8][2 * z]));
            mx[r] = fmaxf(mx[r], peak(overflow[g + r * 8][2 * z + 1]));
        }
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
        mx[r] = fmaxf(mx[r], __shfl_xor_sync(ALL, mx[r], 2));
        mx[r] = fmaxf(mx[r], __shfl_xor_sync(ALL, mx[r], 1));
    }
    if (extra_pages && !SplitTail && w == 0) {
        mx[0] = fmaxf(mx[0], peak(overflow[g][z]));
        mx[1] = fmaxf(mx[1], peak(overflow[g + 8][z]));
        mx[0] = fmaxf(mx[0], peak(overflow[g][min(z + 4, 5)]));
        mx[1] = fmaxf(mx[1], peak(overflow[g + 8][min(z + 4, 5)]));
#pragma unroll
        for (int r = 0; r < 2; r++) {
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(ALL, mx[r], 2));
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(ALL, mx[r], 1));
        }
    }
    if constexpr (Local)
        local_merge<true, W>(block, mx);
    else
        merge<true>(block, mx, W);
#pragma unroll
    for (int r = 0; r < 2; r++) {
        float acc[8];
#pragma unroll
        for (int n = 0; n < 8; n++) {
            float4 v = tot[r][n];
            float4 a =
                make_float4(ex(v.x - mx[r]), ex(v.y - mx[r]), ex(v.z - mx[r]), ex(v.w - mx[r]));
            acc[n] = add(a);
            if (extra_pages && n < 2 && w == 0 && z < 3) {
                float4 b = overflow[g + 8 * r][2 * z + n];
                float4 part;
                part.x = ex(b.x - mx[r]);
                float ss = acc[n] + part.x;
                part.y = ex(b.y - mx[r]);
                ss += part.y;
                part.z = ex(b.z - mx[r]);
                ss += part.z;
                part.w = ex(b.w - mx[r]);
                acc[n] = ss + part.w;
                if constexpr (SplitTail)
                    overflow[g + 8 * r][2 * z + n] = part;
            }
            tot[r][n] = a;
        }
        den[r] = reduce_warp<false>(acc);
    }
    if constexpr (Local)
        local_merge<false, W>(block + 320, den);
    else
        merge<false>(block + 256, den, W);
    ST += h * 12 * P * 4;
    bool tail = extra_pages && b == T - 1;
#pragma unroll
    for (int n = 0; n < 8; n++) {
        int p = w * 32 + (n / 2) * 8 + 2 * z + n % 2;
        evaluate<P, Tail6>(row, h, p, tail, tot[0][n], tot[1][n], den, Q2, QN, ST, TH, B, FRAC, R);
    }
    // local_merge has synchronized the stored exponentials. Warps 0 and 1
    // each score three pages without re-evaluating the exponentials.
    if (extra_pages && w < (SplitTail ? 2 : 1)) {
#pragma unroll
        for (int i = 0; i < (SplitTail ? 1 : 2); i++) {
            int n = SplitTail ? w : i;
            float4 mass[2];
#pragma unroll
            for (int r = 0; r < 2; r++) {
                float4 ar = overflow[g + r * 8][2 * (z % 3) + n];
                if constexpr (SplitTail)
                    mass[r] = ar;
                else
                    mass[r] = make_float4(ex(ar.x - mx[r]), ex(ar.y - mx[r]), ex(ar.z - mx[r]),
                                          ex(ar.w - mx[r]));
            }
            // Match the overflow read above. Only pages 512..517 have valid stats.
            int page = 512 + 2 * (Tail6 ? z % 3 : z) + n;
            evaluate<P, Tail6>(row, h, page, tail, mass[0], mass[1], den, Q2, QN, ST, TH, B,
                        FRAC, R);
        }
    }
}
extern "C" int joint_risk(const unsigned *q, const uint4 *k, const float *q2, const float *qn,
                          const bf *st, const float4 *th, const float *b, const float4 *frac,
                          const float4 *ls, float *out, int h, int t, int p, cudaStream_t stream) {
    dim3 shape(t, h);
    if (p == 441)
        joint<441, 2><<<shape, 448, 0, stream>>>(q, k, q2, qn, st, th, b, frac, ls, out, t);
    else if (p == 518)
        joint<518, 4><<<shape, 512, 0, stream>>>(q, k, q2, qn, st, th, b, frac, ls, out, t);
    else
        return cudaErrorInvalidValue;
    return cudaGetLastError();
}
extern "C" int local_risk(const unsigned *q, const uint4 *k, const float *q2, const float *qn,
                          const bf *st, const float4 *th, const float *b, const float4 *frac,
                          const float4 *ls, float *out, int h, int t, int p, cudaStream_t stream) {
    dim3 shape(t, h);
    if (p == 441)
        joint<441, 1, true><<<shape, 448, 0, stream>>>(q, k, q2, qn, st, th, b, frac, ls, out, t);
    else if (p == 518)
        joint<518, 1, true><<<shape, 512, 0, stream>>>(q, k, q2, qn, st, th, b, frac, ls, out, t);
    else
        return cudaErrorInvalidValue;
    return cudaGetLastError();
}
extern "C" int split_risk(const unsigned *q, const uint4 *k, const float *q2, const float *qn,
                          const bf *st, const float4 *th, const float *b, const float4 *frac,
                          const float4 *ls, float *out, int h, int t, int p, cudaStream_t stream) {
    joint<518, 1, true, true><<<dim3(t, h), 512, 0, stream>>>(
        q, k, q2, qn, st, th, b, frac, ls, out, t);
    return cudaGetLastError();
}
extern "C" int tail6_risk(const unsigned *q, const uint4 *k, const float *q2, const float *qn,
                          const bf *st, const float4 *th, const float *b, const float4 *frac,
                          const float4 *ls, float *out, int h, int t, int p, cudaStream_t stream) {
    joint<518, 1, true, true, true><<<dim3(t, h), 512, 0, stream>>>(
        q, k, q2, qn, st, th, b, frac, ls, out, t);
    return cudaGetLastError();
}
} // namespace joint_risk_impl
