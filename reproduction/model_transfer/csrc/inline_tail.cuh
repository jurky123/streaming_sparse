#include <cuda_bf16.h>
#include <cuda_runtime.h>
// CausVid current page. Match FP32 reductions of the padded [40,1,64,128]
// reference. Only the first group contributes; the Reader still sees four.
namespace inline_tail {
using bf = __nv_bfloat16;
constexpr unsigned ALL = 0xffffffffu;
using short_tail::mean8;
using short_tail::reduce;
using short_tail::sum8;
using tail8_stats_impl::warp_sum;
// Directly pool the last eight token-major rows. One 128-thread CTA per head.
__global__ void aggregate(const bf *K, const bf *V, const float *B, const float *WK,
                          const float *WV, const float *WF, float *KM, float *PV, bf *PK, bf *MEAN,
                          int P) {
    int h = blockIdx.x, d = threadIdx.x;
    int stride = gridDim.x * 128;
    K += h * 128;
    V += h * 128;
    __shared__ float x[8][128], y[8][128], bank[32][129], f[256], rms, dk[128], dv[128], weight[8];
    float keys[8], values[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        keys[i] = __bfloat162float(K[i * stride + d]);
        values[i] = __bfloat162float(V[i * stride + d]);
    }
    float mk = mean8(keys), mv = mean8(values);
    KM[h * 128 + d] = mk;
    MEAN[h * P * 128 + d] = __float2bfloat16(mv);
#pragma unroll
    for (int i = 0; i < 8; i++) {
        x[i][d] = keys[i] - mk;
        y[i][d] = values[i] - mv;
    }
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

    int row = d / 16, lane = d % 16;
    // Reproduce the original 16-lane dot products and serial partial sum.
    float zk = 0.f, zv = 0.f;
#pragma unroll
    for (int c = 0; c < 128; c += 16) {
        int u = c + lane;
        zk = __fmaf_rn(x[row][u], WK[h * 512 + u], zk);
        zv = __fmaf_rn(y[row][u], WV[h * 512 + u], zv);
    }
    dk[d] = zk;
    dv[d] = zv;
    __syncthreads();
    if (d < 32) {
        float z = 0.f;
        if (d < 8) {
            float k = 0, v = 0, a = 0, b = 0;
#pragma unroll
            for (int u = 0; u < 16; u++) {
                k += dk[d * 16 + u];
                v += dv[d * 16 + u];
                a = __fmaf_rn(f[d * 32 + 2 * u] / rms, WF[h * 128 + 2 * u], a);
                b = __fmaf_rn(f[d * 32 + 2 * u + 1] / rms, WF[h * 128 + 2 * u + 1], b);
            }
            z = (k + v) + (a + b);
        }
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

#pragma unroll
    for (int t = 0; t < 8; t++) {
        keys[t] *= weight[t];
        values[t] *= weight[t];
    }
    float pk = sum8(keys), pv = sum8(values);
#pragma unroll
    for (int t = 0; t < 4; t++) {
        PK[h * P * 512 + t * 128 + d] = __float2bfloat16(t ? mk - pk : mk);
        PV[h * 512 + t * 128 + d] = t ? mv : pv;
    }
}
extern "C" int inline_pool8(const bf *K, const bf *V, const float *B, const float *WK,
                            const float *WV, const float *WF, float *KM, float *PV, bf *PK,
                            bf *MEAN, int H, int P, cudaStream_t st) {
    aggregate<<<H, 128, 0, st>>>(K, V, B, WK, WV, WF, KM, PV, PK, MEAN, P);
    return cudaGetLastError();
}
__global__ void finish(const bf *K, const bf *V, const float *KM, const float *PV, const bf *PK,
                       const float *CODE, const float *B, bf *DETAIL, bf *ST, int P) {
    int h = blockIdx.x, l = threadIdx.x, stride = gridDim.x * 128;
    K += h * 128;
    V += h * 128;
    KM += h * 128;
    const float *VM = PV + h * 512 + 128;
    PK += h * P * 512;
    ST += h * P * 48;
    CODE += h * 32;
    B += h * 1024;
    DETAIL += h * P * 24;
    int j = l % 8;
    float a = CODE[j], b = CODE[8 + j], c = CODE[16 + j], d3 = CODE[24 + j];
    bf m0 = __float2bfloat16((((a + b) - c) - d3) * .25f);
    bf m1 = __float2bfloat16((((a - b) + c) - d3) * .25f);
    bf m2 = __float2bfloat16((((a - b) - c) + d3) * .25f);
    if (l < 8) {
        DETAIL[l] = m0;
        DETAIL[l + 8] = m1;
        DETAIL[l + 16] = m2;
    }
    int i = l / 8;
    float code =
        (i < 2 ? 1.f : -1.f) * __bfloat162float(m0) + ((i & 1) ? -1.f : 1.f) * __bfloat162float(m1);
    code += (i == 0 || i == 3 ? 1.f : -1.f) * __bfloat162float(m2);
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
            float a = __bfloat162float(K[t * stride + d]) - mk,
                  b = __bfloat162float(V[t * stride + d]);
            float e = __bfloat162float(V[t * stride + vdim]) - vm;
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
            float dot = 0;
#pragma unroll
            for (int u = 0; u < 8; u++) {
                float psi = __shfl_sync(ALL, code, i * 8 + u);
                dot = __fmaf_rn(psi, B[d * 8 + u], dot);
            }
            float va = (dot + __bfloat162float(__float2bfloat16(mv))) - (i ? 0.f : mv);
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

extern "C" int inline_stats8(const bf *K, const bf *V, const float *KM, const float *PV,
                             const bf *PK, const float *code, const float *basis, bf *detail,
                             bf *st, int H, int P, cudaStream_t stream) {
    finish<<<H, 32, 0, stream>>>(K, V, KM, PV, PK, code, basis, detail, st, P);
    return cudaGetLastError();
}
} // namespace inline_tail
