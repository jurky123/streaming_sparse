// BF16 transfer projections on A100. Preserve the FP32 accumulation, add
// the bias in the epilogue, and round once to the original BF16 result.
#include <cublasLt.h>

namespace {
struct Plan {
    cublasLtHandle_t lt;
    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t a, b, c;
    cublasLtMatmulAlgo_t algo;

    ~Plan() {
        if (desc)
            cublasLtMatmulDescDestroy(desc);
        if (a)
            cublasLtMatrixLayoutDestroy(a);
        if (b)
            cublasLtMatrixLayoutDestroy(b);
        if (c)
            cublasLtMatrixLayoutDestroy(c);
        if (lt)
            cublasLtDestroy(lt);
    }
    int init(int m, int n, int k, const void *bias, int id, int tile, int stages, int swizzle,
             int custom) {
        // torch row-major output [m,n] is column-major [n,m] to Lt.
        constexpr auto bf16 = CUDA_R_16BF;
        const cublasOperation_t op = CUBLAS_OP_T;
        const cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
        if (cublasLtCreate(&lt) ||
            cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op, sizeof(op)) ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)) ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias,
                                           sizeof(bias)) ||
            cublasLtMatrixLayoutCreate(&a, bf16, k, n, k) ||
            cublasLtMatrixLayoutCreate(&b, bf16, k, m, k) ||
            cublasLtMatrixLayoutCreate(&c, bf16, n, m, n) ||
            cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, bf16, bf16, bf16, bf16, id,
                                   &algo))
            return -1;
        auto set = [&](cublasLtMatmulAlgoConfigAttributes_t key, int value) {
            return cublasLtMatmulAlgoConfigSetAttribute(&algo, key, &value, sizeof(value));
        };
        if (set(CUBLASLT_ALGO_CONFIG_TILE_ID, tile) ||
            set(CUBLASLT_ALGO_CONFIG_STAGES_ID, stages) ||
            set(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, swizzle) ||
            (custom && set(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, custom)))
            return -1;
        cublasLtMatmulHeuristicResult_t result{};
        return cublasLtMatmulAlgoCheck(lt, desc, a, b, c, c, &algo, &result) || result.state ||
                       result.workspaceSize
                   ? -1
                   : 0;
    }
};
} // namespace
extern "C" Plan *make_plan(int m, int n, int k, const void *bias, int id, int tile, int stages,
                           int swizzle, int custom) {
    Plan *p = new Plan{};
    if (p->init(m, n, k, bias, id, tile, stages, swizzle, custom)) {
        delete p;
        return nullptr;
    }
    return p;
}
extern "C" int linear(Plan *p, const void *weight, const void *x, void *out, cudaStream_t stream) {
    const float a = 1.f, b = 0.f;
    return cublasLtMatmul(p->lt, p->desc, &a, weight, p->a, x, p->b, &b, out, p->c, out, p->c,
                          &p->algo, nullptr, 0, stream);
}
extern "C" void delete_plan(Plan *p) { delete p; }
