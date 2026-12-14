#include <cuda_bf16.h>
#include <cuda_runtime.h>
// History tails of 8, 16, 24, or 48 tokens. K and V are zero-padded by
// the caller. Each warp of stats() processes one 16-token subgroup.
namespace partial_pages {
using bf = __nv_bfloat16;
constexpr unsigned ALL = 0xffffffffu;

__device__ float group4(float (&x)[4]) { return ((x[0] + x[1]) + x[2]) + x[3]; }
__device__ float page_sum(float (&x)[4][4]) {
    return (group4(x[0]) + group4(x[2])) + (group4(x[1]) + group4(x[3]));
}
__device__ float sum(float a, int n) {
#pragma unroll
    for (int i = 1; i < n; i *= 2)
        a += __shfl_xor_sync(ALL, a, i);
    return a;
}
__device__ int active(int count, int group) { return min(16, max(count - 16 * group, 0)); }

// Match ATen's strided reductions. The padded 64-token page gives four
// warp partials, distinct from the four per-thread sums for a subgroup.
__global__ void center(const bf *K, const bf *V, float *KM, float *VM, float *KA, float *VA,
                       float *KG, float *VG, int count) {
    int h = blockIdx.x, d = threadIdx.x;
    float sk[4][4] = {}, sv[4][4] = {};
#pragma unroll
    for (int g = 0; g < 4; g++) {
        int valid = active(count, g);
        int j = h * 4 + g;
        float k[16], v[16], ak[4] = {}, av[4] = {};
#pragma unroll
        for (int i = 0; i < 16; i++) {
            int off = (j * 16 + i) * 128 + d;
            k[i] = __bfloat162float(K[off]);
            v[i] = __bfloat162float(V[off]);
            sk[i % 4][i / 4] += k[i];
            sv[i % 4][i / 4] += v[i];
            ak[i % 4] += k[i];
            av[i % 4] += v[i];
        }
        float x = group4(ak) / max(valid, 1), y = group4(av) / max(valid, 1);
        KA[j * 128 + d] = x;
        VA[j * 128 + d] = y;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            int off = (j * 16 + i) * 128 + d;
            KG[off] = k[i] - x;
            VG[off] = v[i] - y;
        }
    }
    KM[h * 128 + d] = page_sum(sk) / count;
    VM[h * 128 + d] = page_sum(sv) / count;
}

// The order of the 128 scalar FMAs matches both FP32 cuBLAS projections.
__global__ void proj(const bf *K, const bf *V, const float *KM, const float *Bank, const float *Val,
                     float *P, float *VP) {
    int h = blockIdx.x, d = threadIdx.x, t = d / 32, r = d % 32, base = blockIdx.y * 8;
    __shared__ float x[8][128], v[8][128], bank[32][129], w[128][32];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int off = (h * 64 + base + i) * 128 + d;
        x[i][d] = __bfloat162float(K[off]) - KM[h * 128 + d];
        v[i][d] = __bfloat162float(V[off]);
    }
#pragma unroll
    for (int i = 0; i < 32; i++) {
        bank[i][d] = Bank[h * 4096 + i * 128 + d];
        w[i * 4 + t][r] = Val[h * 4096 + i * 128 + d];
    }
    __syncthreads();
    float k0 = 0, k1 = 0, v0 = 0, v1 = 0;
#pragma unroll 8
    for (int i = 0; i < 128; i++) {
        float a = bank[r][i], b = w[i][r];
        k0 = __fmaf_rn(a, x[t][i], k0);
        k1 = __fmaf_rn(a, x[t + 4][i], k1);
        v0 = __fmaf_rn(b, v[t][i], v0);
        v1 = __fmaf_rn(b, v[t + 4][i], v1);
    }
    int off = (h * 64 + base) * 32 + d;
    P[off] = k0 * 0.08838834764831845f;
    P[off + 128] = k1 * 0.08838834764831845f;
    VP[off] = v0;
    VP[off + 128] = v1;
}

// Each warp reproduces the FP32 vectorized sum over [64,32].
__global__ void scale(const float *P, const float *R, const float *gate, float *F, int count) {
    int h = blockIdx.x, d = threadIdx.x;
    __shared__ float kp[2];
    if (d < 64) {
        const float *buf = d < 32 ? P : R;
        float part[4] = {};
#pragma unroll
        for (int i = 0; i < 16; i++) {
            int j = i * 128 + 4 * (d % 32);
            auto a = reinterpret_cast<const float4 *>(buf + h * 2048 + j)[0];
            if (j < count * 32) {
                part[0] += a.x * a.x;
                part[1] += a.y * a.y;
                part[2] += a.z * a.z;
                part[3] += a.w * a.w;
            }
        }
        float m = sum(group4(part), 32);
        if (d % 32 == 0)
            kp[d / 32] = fmaxf(sqrtf(m / (count * 32)), 1.e-6f);
    }
    __syncthreads();
    float g = 0.1f * tanhf(gate[h * 32 + d % 32]);
#pragma unroll
    for (int i = 0; i < 16; i++) {
        int j = (h * 16 + i) * 128 + d;
        F[j] = P[j] / kp[0] + g * (R[j] / kp[1]);
    }
}

__global__ void pool(const bf *K, const bf *V, const float *KM, const float *VM, const float *ZK,
                     const float *ZV, const float *ZF, bf *PK, float *PV, bf *MEAN, int count) {
    int h = blockIdx.x, d = threadIdx.x;
    __shared__ float wt[64];
    if (d < 64) {
        int n = active(count, d / 16);
        int p = h * 64 + d;
        float z = d < count ? (ZK[p] + ZV[p]) + ZF[p] : 0;
        float avg = sum(z, 16) / max(n, 1);
        z = d < count ? 2.f * tanhf((z - avg) * 0.5f) : -10000.f;
        float m = z;
#pragma unroll
        for (int i = 8; i > 0; i /= 2)
            m = fmaxf(m, __shfl_xor_sync(ALL, m, i));
        float v = expf(z - m), tot = v;
#pragma unroll
        for (int i = 8; i > 0; i /= 2)
            tot += __shfl_xor_sync(ALL, tot, i);
        wt[d] = d < count ? v / tot : 0.f;
    }
    __syncthreads();
    float raw[4], center = 0;
#pragma unroll
    for (int g = 0; g < 4; g++) {
        float ak[4] = {}, av[4] = {};
        int n = active(count, g);
#pragma unroll
        for (int t = 0; t < 16; t++) {
            int off = (h * 64 + g * 16 + t) * 128 + d;
            float w = wt[g * 16 + t];
            ak[t % 4] += __bfloat162float(K[off]) * w;
            av[t % 4] += __bfloat162float(V[off]) * w;
        }
        raw[g] = group4(ak);
        center += raw[g] * (float(n) / count);
        PV[(h * 4 + g) * 128 + d] = n ? group4(av) : VM[h * 128 + d];
    }
#pragma unroll
    for (int g = 0; g < 4; g++)
        PK[(h * 4 + g) * 128 + d] = __float2bfloat16(raw[g] - center + KM[h * 128 + d]);
    MEAN[h * 128 + d] = __float2bfloat16(VM[h * 128 + d]);
}

__global__ void stats(const bf *K, const bf *V, const float *KA, const float *VA, const float *VM,
                      const bf *PK, const float *AP, bf *ST, int count) {
    int h = blockIdx.x, j = threadIdx.x / 32, l = threadIdx.x % 32;
    int valid = active(count, j);
    __shared__ float peaks[4];
    int base = h * 4 + j;
    float err = 0, kn = 0, vn = 0, mag[16] = {}, dev[4] = {};
#pragma unroll
    for (int q = 0; q < 4; q++) {
        int d = l + q * 32;
        int id = base * 128 + d;
        float ak = KA[id], av = VA[id];
        float km = VM[h * 128 + d];
        float x = km - __bfloat162float(__float2bfloat16(km));
        float k = ak - __bfloat162float(PK[id]), v = av - AP[id];
        err += x * x;
        kn += k * k;
        vn += v * v;
        float part[4] = {};
        int vd = 4 * l + q;
        float mv = VA[base * 128 + vd];
#pragma unroll
        for (int t = 0; t < 16; t++) {
            int off = (base * 16 + t) * 128;
            float a = __bfloat162float(K[off + d]) - ak, b = __bfloat162float(V[off + d]);
            float e = __bfloat162float(V[off + vd]) - mv;
            if (t < valid) {
                part[t % 4] += a * a;
                mag[t] += b * b;
                dev[q] += e * e;
            }
        }
        float var = sum(group4(part) / max(valid, 1), 16);
        if (!(l % 16))
            ST[base * 12 + q * 2 + l / 16] = __float2bfloat16(var / 16.f);
    }
    float mx = 0;
#pragma unroll
    for (int t = 0; t < 16; t++)
        mx = fmaxf(mx, sum(mag[t], 32));
    if (!l)
        peaks[j] = mx;
    float sv = sum(group4(dev), 32);
    kn = sum(kn, 32);
    vn = sum(vn, 32);
    err = sum(err, 32);
    __syncthreads();
    if (!l) {
        ST[base * 12 + 8] = __float2bfloat16(sqrtf(kn));
        ST[base * 12 + 9] = __float2bfloat16(sqrtf(vn));
        ST[base * 12 + 10] = __float2bfloat16(sqrtf(sv / max(valid, 1)));
        float peak = fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3]));
        ST[base * 12 + 11] = __float2bfloat16(j == 0 ? sqrtf(err) : j == 1 ? sqrtf(peak) : 0.f);
    }
}

extern "C" int part_center(const bf *k, const bf *v, const float *bank, const float *wv, float *km,
                           float *vm, float *ka, float *va, float *kg, float *vg, float *p,
                           float *vp, int h, int n, cudaStream_t s) {
    center<<<h, 128, 0, s>>>(k, v, km, vm, ka, va, kg, vg, n);
    proj<<<dim3(h, 8), 128, 0, s>>>(k, v, km, bank, wv, p, vp);
    return cudaGetLastError();
}
extern "C" int part_scale(const float *p, const float *r, const float *gate, float *f, int h, int n,
                          cudaStream_t s) {
    scale<<<h, 128, 0, s>>>(p, r, gate, f, n);
    return cudaGetLastError();
}
extern "C" int part_pool(const bf *k, const bf *v, const float *km, const float *vm,
                         const float *zk, const float *zv, const float *zf, bf *pk, float *pv,
                         bf *mean, int h, int n, cudaStream_t s) {
    pool<<<h, 128, 0, s>>>(k, v, km, vm, zk, zv, zf, pk, pv, mean, n);
    return cudaGetLastError();
}
extern "C" int part_stats(const bf *k, const bf *v, const float *ka, const float *va,
                          const float *vm, const bf *pk, const float *ap, bf *st, int h, int n,
                          cudaStream_t s) {
    stats<<<h, 128, 0, s>>>(k, v, ka, va, vm, pk, ap, st, n);
    return cudaGetLastError();
}
} // namespace partial_pages
