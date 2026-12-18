"""Metadata-only C++ tensor views with subsequent checked CUDA launches."""
import importlib.util
import unittest

import torch

from metalport.compiler.extension import resolve
from metalport.runtime import Unsupported


def bind(expr, *, contiguous=True):
    host = """torch::Tensor transform(torch::Tensor);
    PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("apply",&transform);}"""
    device = """
    __global__ void kernel(const float *x, float *y, int n){
        int i=blockIdx.x*blockDim.x+threadIdx.x;
        if(i<n) y[i]=2*x[i]+1;
    }
    torch::Tensor transform(torch::Tensor x){
        auto a=EXPRESSION;
        int n=a.numel();
        auto out=torch::empty_like(a);
        kernel<<<(n+31)/32,32>>>(a.data_ptr<float>(),out.data_ptr<float>(),n);
        return out;
    }
    """
    return resolve(host, device.replace("EXPRESSION", expr + (".contiguous()" if contiguous else "")),
                   None, {}).apply


@unittest.skipUnless(torch.backends.mps.is_available() and importlib.util.find_spec("llvmlite"),
                     "MPS and compiler required")
class Views(unittest.TestCase):
    @torch.inference_mode()
    def test_axis_programs(self):
        x = torch.arange(105, dtype=torch.float32, device="mps").reshape(3, 5, 7)
        for expression, expected in (
            ("x.transpose(-2,-1)", x.transpose(-2,-1)),
            ("x.permute({2,0,1})", x.permute(2,0,1)),
            ("x.unsqueeze(1).transpose(0,1).squeeze(0)", x),
            ("x.narrow(1,-3,2).transpose(0,2)", x[:,2:4].transpose(0,2)),
            ("x.squeeze().narrow(0,1,2)", x[1:]),
            ("x.view({15,7}).t()", x.view(15,7).t()),
            ("x.transpose(0,1).reshape({15,7})", x.transpose(0,1).reshape(15,7)),
        ):
            with self.subTest(expression=expression):
                self.assertTrue(torch.equal(bind(expression)(x), expected * 2 + 1))

    @torch.inference_mode()
    def test_guards(self):
        x = torch.randn((3, 5, 7), device="mps")
        before = x.clone()
        for expression in ("x.transpose(0,3)", "x.permute({0,-3,1})", "x.t()",
                           "x.narrow(1,-1,2)", "x.narrow(0,0,0)", "x.unsqueeze(-5)",
                           "x.transpose(1,2)"):
            with self.subTest(expression=expression), self.assertRaises(Unsupported):
                bind(expression, contiguous=False)(x)
            self.assertTrue(torch.equal(x, before))
