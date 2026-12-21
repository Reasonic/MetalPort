#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>

torch::Tensor project(torch::Tensor a, torch::Tensor b, torch::Tensor initial,
                      int m, int n, int k, int lda, int ldb, int ldc,
                      float alpha, float beta, bool ta, bool tb) {
    auto out = initial.clone();
    auto handle = at::cuda::getCurrentCUDABlasHandle();
    cublasSgemm(handle, ta ? CUBLAS_OP_T : CUBLAS_OP_N,
                tb ? CUBLAS_OP_T : CUBLAS_OP_N, m, n, k, &alpha,
                a.data_ptr<float>(), lda, b.data_ptr<float>(), ldb,
                &beta, out.data_ptr<float>(), ldc);
    return out;
}
