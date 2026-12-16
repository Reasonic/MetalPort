#pragma once
#include "constants.h"
template<typename T>
__global__ void normalize_kernel(const T *x,T *y,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) y[i]=T(adjust(float(x[i]))+1.f);
}
