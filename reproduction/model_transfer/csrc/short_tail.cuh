#include <cuda_bf16.h>
#include <cuda_runtime.h>
// CausVid current page. Match FP32 reductions of the padded [40,1,64,128]
// reference. Only the first group contributes; the Reader still sees four.
namespace short_tail {
using bf = __nv_bfloat16;
constexpr unsigned ALL = 0xffffffffu;
// The pooled sum spans 16 rows. The mean spans 64, with four warp partials.
__device__ float sum8(float (&x)[8]) {
    return (((x[0] + x[4]) + (x[1] + x[5])) + (x[2] + x[6])) + (x[3] + x[7]);
}
__device__ float mean8(float (&x)[8]) {
    return (((x[0] + x[4]) + (x[2] + x[6])) + ((x[1] + x[5]) + (x[3] + x[7]))) * .125f;
}
__device__ float reduce(float x, int length) {
    for (int i = 1; i < length; i *= 2)
        x += __shfl_xor_sync(ALL, x, i);
    return x;
}
__global__ void center(const bf *K, const bf *V, float *KM, float *VM, float *X, float *Y) {
    int h = blockIdx.x, d = threadIdx.x;
    int off = h * 8192 + d;
    float k[8], v[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        k[i] = __bfloat162float(K[off + i * 128]);
        v[i] = __bfloat162float(V[off + i * 128]);
    }
    float a = mean8(k), b = mean8(v);
    KM[h * 128 + d] = a;
    VM[h * 128 + d] = b;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        X[off + i * 128] = k[i] - a;
        Y[off + i * 128] = v[i] - b;
    }
// Keep the original four-batch GEMV geometry.
#pragma unroll 4
    for (int i = 8; i < 64; i++) {
        X[off + i * 128] = -a;
        Y[off + i * 128] = -b;
    }
}
__global__ void project(const float *X, const float *B, float *feature) {
    int h = blockIdx.x, d = threadIdx.x;
    __shared__ float x[8][128], bank[32][129], f[256], rms;
#pragma unroll
    for (int i = 0; i < 8; i++)
        x[i][d] = X[h * 8192 + i * 128 + d];
#pragma unroll
    for (int i = 0; i < 32; i++)
        bank[i][d] = B[h * 4096 + i * 128 + d];
    __syncthreads();
    int t = d / 32, j = d % 32;
    float a = 0, b = 0;
#pragma unroll 16
    for (int k = 0; k < 128; k++) {
        float w = bank[j][k];
        a = __fmaf_rn(x[t][k], w, a);
        b = __fmaf_rn(x[t + 4][k], w, b);
    }
    f[d] = a * .08838834764831845f;
    f[d + 128] = b * .08838834764831845f;
    __syncthreads();
    // The original RMS uses a vectorized float4 sum over 2,048 slots.
    // Only the first 256 components are nonzero.
    if (d < 32) {
        float v = 0;
#pragma unroll
        for (int r = 0; r < 4; r++) {
            float term = 0;
#pragma unroll
            for (int i = 0; i < 2; i++) {
                float x = f[d * 4 + r + i * 128];
                term += x * x;
            }
            v += term;
        }
        v = reduce(v, 32);
        if (!d)
            rms = fmaxf(sqrtf(v / 256.f), 1e-6f);
    }
    __syncthreads();
    feature[h * 512 + d] = f[d] / rms;
    feature[h * 512 + d + 128] = f[d + 128] / rms;
    feature[h * 512 + d + 256] = feature[h * 512 + d + 384] = 0.f;
}

__global__ void pool(const bf *K, const bf *V, const float *KM, const float *VM, const float *zk,
                     const float *zv, const float *zf, bf *PK, float *PV, bf *MEAN) {
    int h = blockIdx.x, d = threadIdx.x;
    __shared__ float weight[8];
    if (d < 32) {
        float z = d < 8 ? zk[h * 64 + d] + zv[h * 64 + d] + zf[h * 16 + d] : 0.f;
        float a = reduce(z, 8);
        z = d < 8 ? 2.f * tanhf((z - a * .125f) * .5f) : -10000.f;
        float m = z;
#pragma unroll
        for (int i = 4; i > 0; i /= 2)
            m = fmaxf(m, __shfl_xor_sync(ALL, m, i));
        float p = expf(z - m), total = p;
#pragma unroll
        for (int i = 4; i > 0; i /= 2)
            total += __shfl_xor_sync(ALL, total, i);
        if (d < 8) {
            weight[d] = p / total;
        }
    }
    __syncthreads();
    float x[8], y[8];
#pragma unroll
    for (int t = 0; t < 8; t++) {
        x[t] = __bfloat162float(K[h * 8192 + t * 128 + d]) * weight[t];
        y[t] = __bfloat162float(V[h * 8192 + t * 128 + d]) * weight[t];
    }
    float a = sum8(x), b = sum8(y), k = KM[h * 128 + d], v = VM[h * 128 + d];
    MEAN[h * 128 + d] = __float2bfloat16(v);
#pragma unroll
    for (int t = 0; t < 4; t++) {
        PK[h * 512 + t * 128 + d] = __float2bfloat16(t ? k - a : k);
        PV[h * 512 + t * 128 + d] = t ? v : b;
    }
}
extern "C" int front8(const bf *K, const bf *V, const float *B, float *KM, float *VM, float *X,
                      float *Y, float *feature, int h, cudaStream_t st) {
    center<<<h, 128, 0, st>>>(K, V, KM, VM, X, Y);
    project<<<h, 128, 0, st>>>(X, B, feature);
    return cudaGetLastError();
}
extern "C" int pool8(const bf *k, const bf *v, const float *km, const float *vm, const float *x,
                     const float *y, const float *f, bf *pk, float *pv, bf *mean, int h,
                     cudaStream_t st) {
    pool<<<h, 128, 0, st>>>(k, v, km, vm, x, y, f, pk, pv, mean);
    return cudaGetLastError();
}
} // namespace short_tail
