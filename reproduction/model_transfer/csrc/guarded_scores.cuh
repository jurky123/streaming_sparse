// All 16 values of one probe and swap share four FP64 mass factors.
// The warp retains the original dimension and probe reduction orders.
namespace early_impl {
constexpr unsigned ALL = 0xffffffffu;
__device__ __forceinline__ void compute(double l, double b, double den, double &diff,
                                        double &exact) {
    exact = exp((l + b) - den);
    double a = exp(l - den);
    diff = fabs(b) < .5 ? a * expm1(fmin(fmax(b, -.5), .5)) : exact - a;
}
__device__ __forceinline__ double fold(double value) {
    value += __shfl_xor_sync(ALL, value, 1);
    value += __shfl_xor_sync(ALL, value, 8);
    value += __shfl_xor_sync(ALL, value, 4);
    return value + __shfl_xor_sync(ALL, value, 2);
}
__device__ __forceinline__ double merge(double value) {
    value += __shfl_xor_sync(ALL, value, 2);
    value += __shfl_xor_sync(ALL, value, 1);
    value += __shfl_xor_sync(ALL, value, 8);
    return value + __shfl_xor_sync(ALL, value, 4);
}
__global__ void exact_gain(const double *__restrict__ DEN, const double *__restrict__ H,
                           const double *__restrict__ E, const double *__restrict__ CAND,
                           const double *__restrict__ MAX, double *__restrict__ OUT,
                           bool *__restrict__ FAIL) {
    int b = blockIdx.x / 8, r = blockIdx.x % 8;
    int m = threadIdx.x / 16, a = threadIdx.x & 15;
    int i = b * 16 + m;
    const double *c = CAND + i * 24 * 34, *rp = c + r * 34, *ap = c + (8 + a) * 34;
    double den = DEN[i * 128 + r * 16 + a];
    double dr, da, xer, xea;
    compute(rp[0], rp[1], den, dr, xer);
    compute(ap[0], ap[1], den, da, xea);
    bool bad = MAX[i] - den > 80;

    __shared__ double gain[16][17];
    __shared__ int invalid[16][17];
    double h = H[i * 16 + a], e = E[i * 16 + a], cr = rp[2 + a] - h, pr = rp[18 + a];
#pragma unroll 8
    for (int t = 0; t < 16; t++) {
        double va = __shfl_sync(ALL, da, t, 16), vr = __shfl_sync(ALL, dr, t, 16);
        double exa = __shfl_sync(ALL, xea, t, 16), exr = __shfl_sync(ALL, xer, t, 16);
        const double *v = c + (8 + t) * 34;
        double delta = va * (v[2 + a] - h) + exa * v[18 + a] - (vr * cr + exr * pr);
        double y = 2 * fold(e * delta) - fold(delta * delta);
        unsigned bb = __ballot_sync(ALL, !isfinite(delta));
        if (a == t) {
            gain[t][m] = y;
            invalid[t][m] = bad || bool(bb & (0xffffu << ((m & 1) * 16)));
        }
    }
    __syncthreads();
    double y = merge(gain[m][a]);
    unsigned bb = __ballot_sync(ALL, invalid[m][a]);
    if (!a) {
        OUT[blockIdx.x * 16 + m] = y * .0625;
        FAIL[blockIdx.x * 16 + m] = bool(bb & (0xffffu << ((m & 1) * 16)));
    }
}
extern "C" int precise_score(const double *den, const double *h, const double *e,
                             const double *cand, const double *maxi, double *out, bool *invalid,
                             int n, cudaStream_t stream) {
    exact_gain<<<n * 8, 256, 0, stream>>>(den, h, e, cand, maxi, out, invalid);
    return cudaGetLastError();
}
} // namespace early_impl
