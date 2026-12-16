#include <torch/extension.h>
#include "kernel.cuh"
#include "constants.h"
torch::Tensor normalize(torch::Tensor x){
    int n=x.numel();
    auto y=torch::empty_like(x);
    AT_DISPATCH_FLOATING_TYPES_AND_HALF(x.scalar_type(), "normalize", [&]{
        normalize_kernel<scalar_t><<<(n+THREADS-1)/THREADS,THREADS>>>(
            x.data_ptr<scalar_t>(),y.data_ptr<scalar_t>(),n);
    });
    return y;
}
