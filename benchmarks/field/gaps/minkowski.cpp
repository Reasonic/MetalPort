#include <Accelerate/Accelerate.h>
template<typename T>
void cpu_gemm(CBLAS_ORDER, CBLAS_TRANSPOSE, CBLAS_TRANSPOSE, int, int, int,
              T, const T*, const T*, T, T*);
// UPSTREAM
extern "C" void reference(int ta,int tb,int m,int n,int k,float alpha,
                          const float* a,const float* b,float beta,float* c) {
    cpu_gemm<float>(CblasRowMajor, ta ? CblasTrans : CblasNoTrans,
                    tb ? CblasTrans : CblasNoTrans, m,n,k,alpha,a,b,beta,c);
}
