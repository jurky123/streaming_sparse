// SM80. Pool one 16-token representative per CTA after the 32->1 projection.
// The old four-warp Triton kernel folds token bits in order 8, 1, 4, 2.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
using BF = __nv_bfloat16;
constexpr unsigned FULL = 0xffffffff;
__device__ __forceinline__ float rows(const float (&x)[16]) {
    float a[8], b[4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        a[i] = x[i] + x[i + 8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        b[i] = a[2 * i] + a[2 * i + 1];
    return (b[0] + b[2]) + (b[1] + b[3]);
}
__device__ __forceinline__ float cols(float v) {
#pragma unroll
    for (int i = 8; i > 0; i /= 2)
        v += __shfl_xor_sync(FULL, v, i);
    return v;
}
__device__ __forceinline__ float row_warp(float v) {
    v += __shfl_xor_sync(FULL, v, 8);
    v += __shfl_xor_sync(FULL, v, 1);
    v += __shfl_xor_sync(FULL, v, 4);
    return v + __shfl_xor_sync(FULL, v, 2);
}

__global__ void projected(const BF *__restrict__ K, const BF *__restrict__ V,
                          const float *__restrict__ F, const float *__restrict__ WK,
                          const float *__restrict__ WV, float *PK, float *PV, float *AUX, int P, int kh,
                          int kp, int kt, int vh, int vp, int vt, int stride) {
#ifdef POOL_BY_HEAD
    // Adjacent CTAs share the same token range in the native [token, head, dim] layout.
    int h = blockIdx.x / 4, r = blockIdx.x % 4, p = blockIdx.y, col = threadIdx.x;
    int rep = (h * P + p) * 4 + r;
#else
    int rep = blockIdx.x, page = rep / 4, r = rep % 4, h = page / P, p = page % P, col = threadIdx.x;
#endif
    int sub = col % 16, first = 8 * sub;
    AUX += rep * stride;
#ifdef POOL_BY_HEAD
    __shared__ __align__(16) float sk[16][132], sv[16][132];
#else
    __shared__ __align__(16) float sk[16][128], sv[16][128];
#endif
    __shared__ float var[128], z[16], vnorm[16], aa[16];
    float k[16], v[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        k[t] = __bfloat162float(K[h * kh + p * kp + (16 * r + t) * kt + col]);
        v[t] = __bfloat162float(V[h * vh + p * vp + (16 * r + t) * vt + col]);
    }
#ifdef POOL_BY_HEAD
    float4 wk[2], wv[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        int i = (4 * h + r) * 32 + sub * 2 + j;
        wk[j] = reinterpret_cast<const float4 *>(WK)[i];
        wv[j] = reinterpret_cast<const float4 *>(WV)[i];
    }
#endif
    float mk = rows(k) * .0625f, mv = rows(v) * .0625f;
    AUX[col] = mk;
    AUX[128 + col] = mv;
    float kd[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        float x = k[t] - mk;
        sk[t][col] = x;
        sv[t][col] = v[t] - mv;
        kd[t] = x * x;
    }
    var[col] = rows(kd) * .0625f;
    __syncthreads();
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        int t = col / 16 + 8 * half;
        float dk = 0.f, dv = 0.f, norm = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d = first + j;
            float x = sk[t][d], y = sv[t][d];
#ifdef POOL_BY_HEAD
            float a = x * reinterpret_cast<float *>(wk)[j];
            float b = y * reinterpret_cast<float *>(wv)[j], c = y * y;
#else
            float a = x * WK[(4 * h + r) * 128 + d], b = y * WV[(4 * h + r) * 128 + d], c = y * y;
#endif
            dk = j ? dk + a : a;
            dv = j ? dv + b : b;
            norm = j ? norm + c : c;
        }
        dk = cols(dk);
        dv = cols(dv);
        norm = cols(norm);
        if (!sub) {
            z[t] = (dk + dv) + F[16 * rep + t];
            vnorm[t] = norm;
        }
    }
    if (col < 32) {
        float acc = var[8 * sub];
#pragma unroll
        for (int j = 1; j < 8; ++j)
            acc += var[8 * sub + j];
        acc += __shfl_xor_sync(FULL, acc, 1);
        if (col < 16 && !(sub & 1))
            AUX[256 + sub / 2] = acc * .0625f;
    }
    __syncthreads();
    if (col < 32) {
        float x = z[sub];
        float norm = row_warp(vnorm[sub]);
        if (!col)
            AUX[264] = __fsqrt_rn(norm * .0625f);
        x = 2.f * tanhf((x - row_warp(x) * .0625f) * .5f);
        float mx = x;
#pragma unroll
        for (int i = 8; i; i /= 2)
            mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, i));
        float a;
        asm("ex2.approx.f32 %0,%1;" : "=f"(a) : "f"((x - mx) * 1.4426950408889634f));
        float fraction;
        asm("div.full.f32 %0,%1,%2;" : "=f"(fraction) : "f"(a), "f"(row_warp(a)));
        if (col < 16)
            aa[col] = fraction;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        k[i] *= aa[i];
        v[i] *= aa[i];
    }
    PK[rep * 128 + col] = rows(k);
    PV[rep * 128 + col] = rows(v);
}
extern "C" void run_pool(const BF *k, const BF *v, const float *f, const float *wk, const float *wv,
                         float *pk, float *pv, float *aux, int h, int p, int kh, int kp, int kt, int vh,
                         int vp, int vt, int stride, cudaStream_t stream) {
#ifdef POOL_BY_HEAD
    dim3 grid(h * 4, p);
#else
    dim3 grid(h * p * 4);
#endif
    projected<<<grid, 128, 0, stream>>>(k, v, f, wk, wv, pk, pv, aux, p, kh, kp, kt, vh, vp, vt,
                                             stride);
}
