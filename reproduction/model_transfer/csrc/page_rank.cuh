#include <cuda_runtime.h>
#include <math_constants.h>
// Stable per-partition page selection for the 5B and 14B transfer windows.
namespace page_rank {
using u = unsigned;
using i64 = long long;
constexpr u FULL = 0xffffffffu;
__device__ __forceinline__ u key(float x) {
    u b = (x == 0.f) ? 0 : __float_as_uint(x);
    u k = (b >> 31) ? ~b : (b ^ 0x80000000u);
    return isnan(x) ? FULL : k;
}
// Sort a short list within each lane; never swap ties. Merge the 32 lists
// by highest key, breaking ties by the lowest original page number.
template <int N, bool Pool = false, bool Remove = false>
__device__ __forceinline__ void order(const float *src, int own, int offset, int size, int take,
                                      i64 *dst, const bool *selected = nullptr) {
    int l = threadIdx.x % 32;
    u val[N], ord[N];
#pragma unroll
    for (int i = 0; i < N; i++) {
        int p = i * 32 + l;
        u value = 0;
        if (p < size) {
            float r = src[p];
            if constexpr (!Pool)
                value = key(p == own ? CUDART_INF_F : r);
            else if constexpr (Remove)
                value = ~key(selected[p] && p != own ? r : CUDART_INF_F);
            else
                value = key(selected[p] ? -CUDART_INF_F : r);
        }
        val[i] = value;
        ord[i] = p < size ? p : FULL;
    }
#pragma unroll
    for (int d = 0; d < N; d++) {
#pragma unroll
        for (int i = (d & 1); i + 1 < N; i += 2) {
            u a = val[i], b = val[i + 1], x = ord[i], y = ord[i + 1];
            ord[i] = a < b ? y : x;
            ord[i + 1] = a < b ? x : y;
            val[i] = max(a, b);
            val[i + 1] = min(a, b);
        }
    }
    int answer = 0;
    for (int j = 0; j < take; j++) {
        u best = __reduce_max_sync(FULL, val[0]);
        u idx = __reduce_min_sync(FULL, best == val[0] ? ord[0] : FULL);
        if (l == j)
            answer = idx;
        if ((idx & 31) == l) {
#pragma unroll
            for (int i = 0; i < N - 1; i++) {
                val[i] = val[i + 1];
                ord[i] = ord[i + 1];
            }
            val[N - 1] = 0;
            ord[N - 1] = FULL;
        }
    }
    if (l < take)
        dst[l] = offset + answer;
}
template <int NH, int NC>
__global__ void sel(const float *__restrict__ R, i64 *__restrict__ OUT, int rows, int A, int H,
                    int T, int h, int c) {
    int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32, l = threadIdx.x % 32;
    if (r >= rows)
        return;
    auto out = OUT + r * (A + h + c);
    auto score = R + r * (A + H + T);
    if (!blockIdx.y) {
        if (l < A)
            out[l] = l;
        order<NH>(score + A, -1, A, H, h, out + A);
    } else
        order<NC>(score + A + H, r % T, A + H, T, c, out + A + h);
}
extern "C" int ranked(const float *r, i64 *dst, int n, int a, int h, int t, int kh, int kc,
                      cudaStream_t stream) {
    dim3 grid((n + 3) / 4, 2);
    if (t == 110)
        sel<10, 4><<<grid, 128, 0, stream>>>(r, dst, n, a, h, t, kh, kc);
    else
        sel<14, 3><<<grid, 128, 0, stream>>>(r, dst, n, a, h, t, kh, kc);
    return cudaGetLastError();
}
template <int N>
__global__ void pool(const float *__restrict__ R, const bool *__restrict__ S, i64 *__restrict__ rem,
                     i64 *__restrict__ add, int rows, int T, int rs0, int rs1, int ms0, int ms1,
                     int offset, int width, int nr, int na, int own) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows)
        return;
    int h = row / T, t = row % T;
    const float *r = R + h * rs0 + t * rs1 + offset;
    const bool *s = S + h * ms0 + t * ms1 + offset;
    if (!blockIdx.y)
        order<N, true, true>(r, own < 0 ? -1 : own + t, offset, width, nr, rem + row * nr, s);
    else
        order<N, true, false>(r, -1, offset, width, na, add + row * na, s);
}
extern "C" int ranked_pool(const float *r, const bool *s, i64 *rem, i64 *add, int rows, int t,
                           int rs0, int rs1, int ms0, int ms1, int offset, int width, int nr,
                           int na, int own, cudaStream_t stream) {
    dim3 grid((rows + 3) / 4, 2);
    if (width <= 128)
        pool<4><<<grid, 128, 0, stream>>>(r, s, rem, add, rows, t, rs0, rs1, ms0, ms1, offset,
                                          width, nr, na, own);
    else if (width <= 320)
        pool<10><<<grid, 128, 0, stream>>>(r, s, rem, add, rows, t, rs0, rs1, ms0, ms1, offset,
                                           width, nr, na, own);
    else
        pool<14><<<grid, 128, 0, stream>>>(r, s, rem, add, rows, t, rs0, rs1, ms0, ms1, offset,
                                           width, nr, na, own);
    return cudaGetLastError();
}
} // namespace page_rank
