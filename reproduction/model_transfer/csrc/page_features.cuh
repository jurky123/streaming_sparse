// Frozen Page64 projection for SM80. K/V are BF16, packed weights are FP32.
namespace page_features_impl {
using bf = __nv_bfloat16;
using u = unsigned;
constexpr u full = 0xffffffffu;
__device__ __forceinline__ float tf(float x) {
    unsigned v;
    asm("cvt.rna.tf32.f32 %0,%1;" : "=r"(v) : "f"(x));
    return __uint_as_float(v);
}
__device__ __forceinline__ float divf(float x, float y) {
    float v;
    asm("div.full.f32 %0,%1,%2;" : "=f"(v) : "f"(x), "f"(y));
    return v;
}
__device__ __forceinline__ void dot(float4 &z, float4 x, float2 y) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(z.x), "+f"(z.y), "+f"(z.z), "+f"(z.w)
        : "r"(__float_as_uint(x.x)), "r"(__float_as_uint(x.y)), "r"(__float_as_uint(x.z)),
          "r"(__float_as_uint(x.w)), "r"(__float_as_uint(y.x)), "r"(__float_as_uint(y.y)));
}
// Match Triton’s TF32 kWidth=2. Even dimensions of every D16 come first, then odd.
__global__ void prep(const float *bank, float2 *dst) {
    int h = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = i % 32, n = i / 32 % 4, k = i / 128;
    int f = n * 8 + lane / 4, d = k / 2 * 16 + lane % 4 * 2 + k % 2;
    float x = bank[(h * 32 + f) * 128 + d], y = bank[(h * 32 + f) * 128 + d + 8];
    float a = tf(x), b = tf(y);
    dst[h * 4096 + i] = make_float2(a, b);
    dst[h * 4096 + 2048 + i] = make_float2(x - a, y - b);
}
extern "C" int weight_pack(const float *w, float2 *dst, int h, cudaStream_t st) {
    prep<<<dim3(8, h), 256, 0, st>>>(w, dst);
    return cudaGetLastError();
}
struct Smem {
    __align__(16) uint4 kv[64][16];
    __align__(16) float sum[4][128];
    float km[128];
    float peak[8];
    float top[4][32];
};
// Page means combine 8 rows per lane, then the two half warps, then warps 0/2 and 1/3.
template <bool value, bool save, bool vector>
__device__ __forceinline__ void page(const bf *k, int step, Smem &sm, float *out) {
    int t = threadIdx.x / 16, d = threadIdx.x % 16, w = threadIdx.x / 32;
    __align__(16) float total[8] = {};
    float peak = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int r = t + j * 8;
        uint4 x = reinterpret_cast<const uint4 *>(k + r * step)[d];
        if (save)
            sm.kv[r][d ^ (r & 7)] = x;
        float sq = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float a = __bfloat162float(reinterpret_cast<const bf *>(&x)[i]);
            total[i] += a;
            sq += a * a;
        }
        if (value) {
#pragma unroll
            for (int s = 8; s; s /= 2)
                sq += __shfl_xor_sync(full, sq, s);
            peak = fmaxf(peak, sq);
        }
    }
    if (value && d == 0)
        sm.peak[t] = peak;
    if constexpr (vector) {
#pragma unroll
        for (int i = 0; i < 8; i++)
            total[i] += __shfl_xor_sync(full, total[i], 16);
        if (!(t & 1)) {
#pragma unroll
            for (int i = 0; i < 2; i++)
                reinterpret_cast<float4 *>(sm.sum[w])[d * 2 + i] =
                    reinterpret_cast<float4 *>(total)[i];
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float a = total[i] + __shfl_xor_sync(full, total[i], 16);
            if (!(t & 1))
                sm.sum[w][d * 8 + i] = a;
        }
    }
    __syncthreads();
    int idx = threadIdx.x;
    float m = ((sm.sum[0][idx] + sm.sum[2][idx]) + (sm.sum[1][idx] + sm.sum[3][idx])) / 64.f;
    if (!value)
        sm.km[idx] = m;
    out[idx + (value ? 128 : 0)] = m;
    if (value && idx < 32) {
        float a = sm.peak[idx % 8];
        for (int s = 4; s; s /= 2)
            a = fmaxf(a, __shfl_xor_sync(full, a, s));
        if (!idx)
            out[256] = sqrtf(a);
    }
    __syncthreads();
}
__device__ __forceinline__ float readK(Smem &sm, int r, int part, int j, bool center) {
    int block = part / 2 * 2 + j / 4;
    int idx = 2 * (j % 4) + part % 2;
    auto z = &sm.kv[r][block ^ (r & 7)];
    float v = __bfloat162float(reinterpret_cast<bf *>(z)[idx]);
    return center ? v - sm.km[block * 8 + idx] : v;
}
template <bool center>
__device__ __forceinline__ void project(Smem &sm, const float2 *w, float4 (&acc)[4]) {
    int l = threadIdx.x % 32, row = threadIdx.x / 32 * 16 + l / 4;
    int j = l % 4;

#pragma unroll
    // Keep the three TF32x3 products in order. BF16 V has no residual.
    for (int part = center ? 0 : 1; part < 3; part++) {
#pragma unroll 4
        for (int k = 0; k < 16; k++) {
            float x = readK(sm, row, k, j, center), y = readK(sm, row + 8, k, j, center);
            float z = readK(sm, row, k, j + 4, center), v = readK(sm, row + 8, k, j + 4, center);
            float4 a = center ? make_float4(tf(x), tf(y), tf(z), tf(v)) : make_float4(x, y, z, v);
            float4 r = make_float4(x - a.x, y - a.y, z - a.z, v - a.w);
            if (!part)
                a = r;
#pragma unroll
            for (int n = 0; n < 4; n++)
                dot(acc[n], a, w[(part == 1 ? 2048 : 0) + k * 128 + n * 32 + l]);
        }
    }
}
__device__ __forceinline__ float rms(float4 (&a)[4], Smem &sm) {
    int l = threadIdx.x % 32, w = threadIdx.x / 32;
    float t = 0;
#pragma unroll
    for (int n = 0; n < 4; n++) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
            float x = reinterpret_cast<float *>(&a[n])[j], y = reinterpret_cast<float *>(&a[n])[j + 2];
            float sq = x * x + y * y;
#pragma unroll
            for (int k = 16; k > 2; k /= 2)
                sq += __shfl_xor_sync(full, sq, k);
            if (l < 4)
                sm.top[w][n * 8 + 2 * l + j] = sq;
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int col = i / 2 * 8 + 2 * (l & 3) + i % 2;
        float a = (sm.top[0][col] + sm.top[2][col]) + (sm.top[1][col] + sm.top[3][col]);
        t += a;
    }
    t += __shfl_xor_sync(full, t, 2);
    t += __shfl_xor_sync(full, t, 1);
    return fmaxf(1.e-6f, sqrtf(t / 2048.f));
}

template <bool Max> __device__ __forceinline__ float red(float a, float b) {
    return Max ? fmaxf(a, b) : a + b;
}

template <bool Max>
__device__ __forceinline__ void token_reduce(float4 (&a)[4], Smem &sm, float (&out)[8]) {
    int l = threadIdx.x % 32, w = threadIdx.x / 32;
#pragma unroll
    for (int n = 0; n < 4; n++) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const float *f = reinterpret_cast<const float *>(&a[n]);
            float t = red<Max>(f[j], f[j + 2]);
#pragma unroll
            for (int k = 16; k > 2; k /= 2)
                t = red<Max>(t, __shfl_xor_sync(full, t, k));
            if (l < 4)
                sm.top[w][n * 8 + 2 * l + j] = t;
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int c = i / 2 * 8 + 2 * (l & 3) + i % 2;
        out[i] = red<Max>(red<Max>(sm.top[0][c], sm.top[2][c]), red<Max>(sm.top[1][c], sm.top[3][c]));
    }
    __syncthreads();
}
__device__ __forceinline__ float exp_fast(float x) {
    float y;
    asm("ex2.approx.f32 %0,%1;" : "=f"(y) : "f"(x * 1.4426950408889634f));
    return y;
}

template <bool cheap, bool vector = false>
__global__
__launch_bounds__(128, cheap ? 3 : 4) void features(const bf *K, const bf *V, const float2 *BANK,
                                                    const float *wf, float *feat, float *summary,
                                                    const float2 *GV, const float *Gate, int P, int H) {
    __shared__ Smem sm;
    int h = vector ? blockIdx.x % H : blockIdx.x / P;
    int p = vector ? blockIdx.x / H : blockIdx.x % P;
    int b = h * P + p;
    int d = threadIdx.x, w = d / 32, l = d % 32;
    int start = p * 64 * H * 128 + h * 128;
    if constexpr (cheap)
        page<true, false, vector>(V + start, H * 128, sm, summary + b * 257);
    page<false, true, vector>(K + start, H * 128, sm, summary + b * 257);
    float4 a[4] = {};
    project<true>(sm, BANK + 4096 * h, a);
#pragma unroll
    for (int n = 0; n < 4; n++) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float &v = reinterpret_cast<float *>(&a[n])[j];
            v *= .08838834764831843f;
        }
    }
    float r = rms(a, sm);

    if constexpr (!cheap) {
        float4 vp[4] = {}, aa[4] = {}, mm[4] = {};
        float top[8], den[8], mean[8];
        page<true, true, vector>(V + start, H * 128, sm, summary + b * 257);
        project<false>(sm, GV + 4096 * h, vp);
        token_reduce<true>(a, sm, top);
#pragma unroll
        for (int i = 0; i < 16; i++) {
            int j = (i / 4) * 2 + i % 2;
            reinterpret_cast<float *>(aa)[i] = exp_fast(reinterpret_cast<float *>(a)[i] - top[j]);
        }
        token_reduce<false>(aa, sm, den);
#pragma unroll
        for (int i = 0; i < 16; i++) {
            int j = (i / 4) * 2 + i % 2;
            float &wgt = reinterpret_cast<float *>(aa)[i];
            wgt = divf(wgt, den[j]);
            reinterpret_cast<float *>(mm)[i] = wgt * reinterpret_cast<float *>(vp)[i];
        }
        token_reduce<false>(mm, sm, mean);
#pragma unroll
        for (int i = 0; i < 16; i++) {
            int j = (i / 4) * 2 + i % 2;
            float &v = reinterpret_cast<float *>(vp)[i];
            v = reinterpret_cast<float *>(aa)[i] * 64.f * (v - mean[j]);
        }
        float rr = rms(vp, sm);
#pragma unroll
        for (int i = 0; i < 16; i++) {
            int f = i / 4 * 8 + 2 * (l % 4) + i % 2;
            float &t = reinterpret_cast<float *>(a)[i];
            t = divf(t, r) + .1f * tanhf(Gate[h * 32 + f]) * divf(reinterpret_cast<float *>(vp)[i], rr);
        }
        r = 1;
    }
    auto z = reinterpret_cast<float2 *>(sm.kv);

#pragma unroll
    for (int n = 0; n < 4; n++) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
            int idx = (w * 16 + l / 4 + j * 8) * 16 + n * 4 + l % 4;
            float2 x = reinterpret_cast<float2 *>(&a[n])[j];
            float2 v = reinterpret_cast<const float2 *>(wf)[(h * 4 + w) * 16 + n * 4 + l % 4];
            z[idx] = make_float2(divf(x.x, r) * v.x, divf(x.y, r) * v.y);
        }
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int t = w * 16 + l / 8 + i * 4;
        float4 v = reinterpret_cast<float4 *>(z)[t * 8 + l % 8];
        float y = v.x + v.y + v.z + v.w;
        y += __shfl_xor_sync(full, y, 4);
        y += __shfl_xor_sync(full, y, 2);
        y += __shfl_xor_sync(full, y, 1);
        if (!(l & 7))
            feat[b * 64 + t] = y;
    }
}

extern "C" int page_features(const bf *k, const bf *v, const float2 *bank, const float *wf, float *feat,
                             float *summary, const float2 *gv, const float *gate, int p, int h, int mode,
                             cudaStream_t st) {
    if (mode)
        features<true><<<h * p, 128, 0, st>>>(k, v, bank, wf, feat, summary, gv, gate, p, h);
    else
        features<false><<<h * p, 128, 0, st>>>(k, v, bank, wf, feat, summary, gv, gate, p, h);
    return cudaGetLastError();
}
extern "C" int vector_features(const bf *k, const bf *v, const float2 *bank, const float *wf,
                               float *feat, float *summary, const float2 *gv, const float *gate,
                               int p, int h, int mode, cudaStream_t st) {
    if (mode)
        features<true, true><<<h * p, 128, 0, st>>>(k, v, bank, wf, feat, summary, gv, gate, p, h);
    else
        features<false, true><<<h * p, 128, 0, st>>>(k, v, bank, wf, feat, summary, gv, gate, p, h);
    return cudaGetLastError();
}
} // namespace page_features_impl
