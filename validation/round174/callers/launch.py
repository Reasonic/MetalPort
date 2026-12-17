"""Kernel launch forms with runtime shapes and optional pointers."""

import cupy as cp


def positional(source, x, y, width):
    op = cp.RawKernel(source, "neighbors")
    op(
        (x.numel() // width,),
        (width,),
        (x.data_ptr(), y.data_ptr(), cp.int32(3)),
        shared_mem=width * 4,
    )


def shared(x, y, width):
    op = cp.RawKernel(
        """
    extern "C" __global__ void reverse_tile(float* x,float* y){
        extern __shared__ float temp[];
        int t=threadIdx.x,base=blockIdx.x*blockDim.x;
        temp[t]=__ldg(x+base+t);
        __syncthreads();
        y[base+t]=temp[blockDim.x-1-t];
    }""",
        "reverse_tile",
    )
    op(
        grid=(x.numel() // width,),
        block=(width,),
        args=[x.data_ptr(), y.data_ptr()],
        shared_mem=width * 4,
    )


def variants():
    code = """
    extern "C" __global__ void bias(const float *x,const float *b,float *y){
        int i=threadIdx.x;
        float v=__ldg(x+i);
        if (b != nullptr) v+=b[i];
        y[i]=v;
    }"""
    return cp.RawModule(code=code).get_function("bias"), cp.RawKernel(code, "bias")
