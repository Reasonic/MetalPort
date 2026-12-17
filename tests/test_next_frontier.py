"""Compiler safeguards at the extended compatibility boundary."""

import unittest
from importlib.util import find_spec
from shutil import which

import numpy as np
import torch

import metalport
from metalport import cupy_ops as cp
from metalport.compiler import cuda, use_compiler
from metalport.runtime import Unsupported


@unittest.skipUnless(
    which("clang++") and find_spec("llvmlite") and torch.backends.mps.is_available(),
    "Requires Clang, LLVM and MPS",
)
class CompilerBoundary(unittest.TestCase):
    @torch.inference_mode()
    def test_template_and_checked_short(self):
        op = cuda(
            """
        template<class T> __global__ void scale(T* a, unsigned short value) {
            a[threadIdx.x] = T(value);
        }""",
            "scale",
        )
        out = torch.empty(7, device="mps")
        op.launch((1,), (7,), (out, np.uint16(50001)), full=True)
        torch.testing.assert_close(out.cpu(), torch.full((7,), 50001.0))
        with self.assertRaises(Unsupported):
            op.launch((1,), (7,), (out, 50001))

    @torch.inference_mode()
    def test_atomic_result_is_block_local(self):
        src = """__global__ void sum(const float* a,float* acc,float* out) {
            int i=threadIdx.x;
            atomicAdd(acc,a[i]);
            __syncthreads();
            out[i]=*acc;
        }"""
        op = cuda(src, "sum")
        a = torch.arange(32, dtype=torch.float32, device="mps")
        acc = torch.zeros(1, device="mps")
        out = torch.zeros_like(a)
        op.launch((1,), (32,), (a, acc, out))
        torch.testing.assert_close(out.cpu(), torch.full((32,), 496.0))
        with self.assertRaises(Unsupported):
            op.launch((2,), (32,), (a, acc, out))
        self.assertEqual(acc.item(), 496.0)
        torch.testing.assert_close(out.cpu(), torch.full((32,), 496.0))
        with self.assertRaises(Unsupported):
            cuda(src.replace("__syncthreads();", ""), "sum")

    @torch.inference_mode()
    def test_single_warp_half_and_assertion(self):
        op = cuda(
            """
        __global__ void mirror(const half* a, half* b, int n) {
            __shared__ half data[64];
            int i=threadIdx.x;
            data[i]=a[i];
            __syncwarp();
            assert(i<n);
            b[i]=data[31-i];
        }""",
            "mirror",
        )
        a = torch.arange(64, device="mps", dtype=torch.float16)
        b = torch.zeros_like(a)
        op.launch((1,), (32,), (a, b, 32))
        torch.testing.assert_close(b[:32].cpu(), a[:32].cpu().flip(0))
        b.zero_()
        for count, n in [(64, 64), (32, 31)]:
            with self.assertRaises(Unsupported):
                op.launch((1,), (count,), (a, b, n))
            self.assertEqual(b.sum().item(), 0)

    @torch.inference_mode()
    def test_raw_variants_never_reinterpret_the_wrong_buffer(self):
        code = """extern "C" __global__ void typed(const void *x,void *y,int dtype) {
            int i=threadIdx.x;
            if(dtype==0) ((float*)y)[i]=((const float*)x)[i]*2.f;
            else ((__half*)y)[i]=__float2half(__half2float(((const __half*)x)[i])*2.f);
        }"""
        with use_compiler(), metalport.enable("mps"):
            op = cp.RawKernel(code, "typed")
            op.compile()
            for dtype, flag in [
                (torch.float32, 0),
                (torch.float16, 3),
                (torch.float32, 0),
            ]:
                a = torch.arange(8, device="mps", dtype=dtype)
                out = torch.zeros_like(a)
                args = cp.asarray(a), cp.asarray(out)
                op((1,), (8,), (*args, np.int32(flag)))
                torch.testing.assert_close(out.cpu(), a.cpu() * 2)
                with self.assertRaises(Unsupported):
                    op((1,), (8,), (*args, np.int32(not flag)))

    @torch.inference_mode()
    def test_header_subset_and_direct_comparison(self):
        op = cuda(
            """
        #include "helper_math.cuh"
        __global__ void shift(const float* x,float *out) {
            int i=threadIdx.x;
            float3 a=make_float3(x[i],0.f,0.f);
            out[i]=length(a)<1e-7 ? 0.f : float(x[i]*3.141592653589793);
        }""",
            "shift",
        )
        a = torch.tensor([0.0, 1.0e-8, 1.0e-7, 2.0, -1.0], device="mps")
        out = torch.zeros_like(a)
        op.launch((1,), (5,), (a, out), full=True)
        x = a.cpu().double()
        torch.testing.assert_close(
            out.cpu(), torch.where(x.abs() < 1.0e-7, 0.0, x * torch.pi).float()
        )
        with self.assertRaises(Unsupported):
            cuda(
                '#include "../helper_math.cuh"\n__global__ void no(float *a){a[0]=1.f;}',
                "no",
            )
