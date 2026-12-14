// Inference only, A100. Reuse the original LayerNorm implementation and
// its PyTorch reduction order. Keep FP contraction disabled unless explicit.
#include "../../../local_experiments/video_runtime_v1/csrc/layernorm_mod.cu"

namespace transfer_backbone {
inline float epsilon(int bits) {
    float e;
    memcpy(&e, &bits, sizeof(e));
    return e;
}
extern "C" int bb_norm(const Four *x, const Four *add, const Four *s, const Four *t,
                       const Four *gate, Four *sum, Four *out, int dim, int n, int frame_len,
                       int stride, int eps_bits, int kind, cudaStream_t stream) {
    const float eps = epsilon(eps_bits);
    const int ss = stride / 4;
    if (kind == 0)
        normalize_modulate<Stage::Modulate, 5120><<<n, 128, 0, stream>>>(
            x, s, t, out, eps, frame_len, ss, ss, nullptr, nullptr, nullptr, 0);
    else if (kind == 1)
        normalize_modulate<Stage::AddModulate, 5120>
            <<<n, 128, 0, stream>>>(x, s, t, out, eps, frame_len, ss, ss, add, sum, nullptr, 0);
    else if (dim == 3072)
        normalize_modulate<Stage::GatedAffine, 3072>
            <<<n, 128, 0, stream>>>(x, s, t, out, eps, frame_len, 0, 0, add, sum, gate, ss);
    else
        normalize_modulate<Stage::GatedAffine, 5120>
            <<<n, 128, 0, stream>>>(x, s, t, out, eps, frame_len, 0, 0, add, sum, gate, ss);
    return cudaGetLastError();
}

// One warp owns a row. Match the contiguous mean of four independent
// FP32 sums. Round to BF16 both before and after the learned weight.
template <int D, bool Rotate = false, bool LongLive = false, bool Cache = false>
__global__ void rms(const Four *__restrict__ X, const Four *__restrict__ W, Four *__restrict__ O,
                    int n, float eps, const double2 *freq = nullptr, int gh = 0, int gw = 0,
                    int start = 0, const float2 *cos = nullptr, const float2 *sin = nullptr,
                    Four *raw = nullptr) {
    constexpr int N = D / 128;
    int l = threadIdx.x % 32, row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= n)
        return;
    const Four *x = X + row * (D / 4) + l;
    float accum[4] = {};
    Four reg[N];
#pragma unroll
    for (int i = 0; i < N; i++) {
        Four a = x[i * 32];
        reg[i] = a;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float v = __bfloat162float(a.x[j]);
            accum[j] = __fadd_rn(accum[j], __fmul_rn(v, v));
        }
    }
    float y = ((accum[0] + accum[1]) + accum[2]) + accum[3];
#pragma unroll
    for (int k = 1; k < 32; k *= 2)
        y += __shfl_xor_sync(0xffffffffu, y, k);
    float inv = rsqrtf(__fmul_rn(y, 1.f / D) + eps);
    Four *out = O + row * (D / 4) + l;
    // Each lane owns the same two rotary pairs in every 128-wide head.
    float2 c, s;
    if constexpr (LongLive) {
        c = cos[row * 32 + l];
        s = sin[row * 32 + l];
    }
    double2 z[2];
    if constexpr (Rotate) {
// One 128-wide head per iteration. All heads use the same angles.
#pragma unroll
        for (int j = 0; j < 2; j++) {
            int t = l * 2 + j;
            int id = t < 22 ? row / (gh * gw) + start : t < 43 ? (row / gw) % gh : row % gw;
            z[j] = freq[id * 64 + t];
        }
    }
#pragma unroll
    for (int i = 0; i < N; i++) {
        Four a = reg[i], b = W[i * 32 + l], dst;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            BF t = __float2bfloat16_rn(__bfloat162float(a.x[j]) * inv);
            dst.x[j] = __float2bfloat16_rn(__bfloat162float(t) * __bfloat162float(b.x[j]));
        }
        if constexpr (Rotate) {
#pragma unroll
            for (int k = 0; k < 2; k++) {
                double re = __bfloat162float(dst.x[k * 2]), im = __bfloat162float(dst.x[k * 2 + 1]);
                dst.x[k * 2] = __float2bfloat16_rn(__double2float_rn(re * z[k].x - im * z[k].y));
                dst.x[k * 2 + 1] =
                    __float2bfloat16_rn(__double2float_rn(re * z[k].y + im * z[k].x));
            }
        }
        if constexpr (LongLive) {
            // Preserve both BF16 rounding points and the Triton FMA order.
            if constexpr (Cache)
                raw[row * N * 32 + i * 32 + l] = dst;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float a = __bfloat162float(dst.x[j * 2]), b = __bfloat162float(dst.x[j * 2 + 1]);
                float co = j ? c.y : c.x, si = j ? s.y : s.x;
                dst.x[j * 2] = __float2bfloat16_rn(__fmaf_rn(a, co, -b * si));
                dst.x[j * 2 + 1] = __float2bfloat16_rn(__fmaf_rn(b, co, a * si));
            }
        }
        out[i * 32] = dst;
    }
}
extern "C" int bb_rms(const Four *x, const Four *w, Four *out, int n, int d, int eps,
                      cudaStream_t st) {
    if (d == 3072)
        rms<3072><<<(n + 3) / 4, 128, 0, st>>>(x, w, out, n, epsilon(eps));
    else
        rms<5120><<<(n + 1) / 2, 64, 0, st>>>(x, w, out, n, epsilon(eps));
    return cudaGetLastError();
}
extern "C" int bb_rms_rope5(const Four *x, const Four *w, const float2 *c, const float2 *s,
                           Four *out, Four *raw, int eps, int cache, cudaStream_t st) {
    if (cache)
        rms<3072, false, true, true><<<1760, 128, 0, st>>>(
            x, w, out, 7040, epsilon(eps), nullptr, 0, 0, 0, c, s, raw);
    else
        rms<3072, false, true><<<1760, 128, 0, st>>>(
            x, w, out, 7040, epsilon(eps), nullptr, 0, 0, 0, c, s);
    return cudaGetLastError();
}
extern "C" int bb_rope14(const Four *x, const Four *w, Four *out, const double2 *freq, int n,
                         int gh, int gw, int start, int eps, cudaStream_t st) {
    rms<5120, true><<<(n + 1) / 2, 64, 0, st>>>(x, w, out, n, epsilon(eps), freq, gh, gw, start);
    return cudaGetLastError();
}

// Window of 32 x 880 tokens. Keep the first frame. Roll 23 frames left by
// eight, using disjoint ownership by position in an eight-frame chunk.

template <typename T> __global__ void update5(T *K, T *V, const T *k, const T *v, int d) {
    T *base = blockIdx.y ? V : K;
    const T *new_data = blockIdx.y ? v : k;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8 * d)
        return;
    T a = base[i + 9 * d];
    T b = base[i + 17 * d];
    T c = i < 7 * d ? base[i + 25 * d] : T{};
    int j = i < 7 * d ? i + d : i - 7 * d;
    T x = new_data[j];
    base[i + d] = a;
    base[i + 9 * d] = b;
    if (i < 7 * d)
        base[i + 17 * d] = c;
    // The last write has to be on the same chain as the reads above.
    base[j + 24 * d] = x;
}

extern "C" int bb_roll5(uint4 *K, uint4 *V, const uint4 *k, const uint4 *v, cudaStream_t st) {
    constexpr int d = 880 * 3072 / 8;
    update5<uint4><<<dim3(8 * d / 256, 2), 256, 0, st>>>(K, V, k, v, d);
    return cudaGetLastError();
}
// Each thread owns one residue modulo the three-frame eviction stride.
// Read all sources along this chain before writing its destinations.
template <typename T> __global__ void slide(T *K, T *V, int d) {
    T *base = blockIdx.y ? V : K;
    base += d;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3 * d)
        return;
    int stride = 3 * d;
    T x[6];
#pragma unroll
    for (int j = 0; j < 6; j++) {
        int at = i + (j + 1) * stride;
        x[j] = at < 20 * d ? base[at] : T{};
    }
#pragma unroll
    for (int j = 0; j < 6; j++)
        base[i + j * stride] = x[j];
    if (i < 2 * d)
        base[i + 6 * stride] = T{};
}

// Reapply only temporal RoPE to the original first frame. Keep the
// spatial channels untouched and never rotate an already rotated anchor.
__global__ void anchor(BF *K, const BF *first, const double2 *f, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int p = i % 22, off = i / 22 * 128 + 2 * p;
    double a = __bfloat162float(first[off]), b = __bfloat162float(first[off + 1]);
    double2 t = f[p];
    K[off] = __float2bfloat16_rn(__double2float_rn(a * t.x - b * t.y));
    K[off + 1] = __float2bfloat16_rn(__double2float_rn(a * t.y + b * t.x));
}
extern "C" int bb_roll14(uint4 *k, uint4 *v, const BF *first, const double2 *f, cudaStream_t st) {
    constexpr int d = 1560 * 5120 / 8, n = 1560 * 40 * 22;
    slide<<<dim3((3 * d + 255) / 256, 2), 256, 0, st>>>(k, v, d);
    anchor<<<(n + 255) / 256, 256, 0, st>>>((BF *)k, first, f, n);
    return cudaGetLastError();
}

// Three CTAs per token. Each one owns 8 heads and reuses the angle
// pair for four successive rows. Keep the two FMA orders of LongLive's
// original Triton rotation; changing either can alter the rounded BF16.
__global__ void rotate5(const __nv_bfloat162 *__restrict__ X, const float *__restrict__ cos,
                        const float *__restrict__ sin, __nv_bfloat162 *__restrict__ Y) {
    int i = blockIdx.x * 512 + threadIdx.x;
    int pos = blockIdx.x / 3 * 64 + threadIdx.x % 64;
    float c = cos[pos], s = sin[pos];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int off = i + j * 128;
        float2 p = __bfloat1622float2(X[off]);
        float re = __fmaf_rn(p.x, c, -p.y * s);
        float im = __fmaf_rn(p.y, c, p.x * s);
        Y[off] = __floats2bfloat162_rn(re, im);
    }
}
extern "C" int bb_rope5(const __nv_bfloat162 *x, const float *c, const float *s, __nv_bfloat162 *y,
                        int n, cudaStream_t stream) {
    rotate5<<<n * 3, 128, 0, stream>>>(x, c, s, y);
    return cudaGetLastError();
}
} // namespace transfer_backbone
