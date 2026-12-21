#include <cublas_v2.h>
#include <ATen/cuda/CUDAContext.h>
enum CBLAS_TRANSPOSE { CblasNoTrans=111, CblasTrans=112 };
#define CUBLAS_CHECK(x) x
template<typename T>
void gpu_gemm(cublasHandle_t, CBLAS_TRANSPOSE, CBLAS_TRANSPOSE,
              int, int, int, T, const T*, const T*, T, T*);
// UPSTREAM
torch::Tensor project(torch::Tensor a, torch::Tensor b, torch::Tensor initial,
                      int m, int n, int k, float alpha, float beta, bool ta, bool tb) {
    auto out = initial.clone();
    gpu_gemm<float>(at::cuda::getCurrentCUDABlasHandle(),
                    ta ? CblasTrans : CblasNoTrans, tb ? CblasTrans : CblasNoTrans,
                    m,n,k,alpha,a.data_ptr<float>(),b.data_ptr<float>(),beta,out.data_ptr<float>());
    return out;
}
