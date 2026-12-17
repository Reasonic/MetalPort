"""Bounded setup helpers, host slices and score ordering."""

import importlib.util
from pathlib import Path
import shutil
import tempfile
import unittest

import torch
import metalport
from metalport.compiler import use_compiler
from metalport.compiler.project import declaration
from metalport.compiler.extension import resolve
from metalport.runtime import Unsupported

BUILD = """from torch.utils.cpp_extension import CUDAExtension, CppExtension, CUDA_HOME
import os, glob, torch
from setuptools import setup
raise RuntimeError("do not execute")
def build():
    root=os.path.dirname(os.path.abspath(__file__))
    src=os.path.join(root,"src")
    sources=glob.glob(os.path.join(src,"*.cpp"))
    extension=CppExtension
    if (os.environ.get("FORCE_CUDA") or torch.cuda.is_available()) and CUDA_HOME is not None:
        extension=CUDAExtension
        sources+=glob.glob(os.path.join(src,"*.cu"))
    else:
        raise RuntimeError
    return [extension("new_ext",sources,include_dirs=[src])]
setup(name="new_ext",version="2.1",ext_modules=build())
"""
HOST = """torch::Tensor rows(torch::Tensor,int);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("apply",&rows);}"""
CUDA = """
__global__ void copy_row(float *x, float *y){int i=threadIdx.x; y[i]=x[i]+1;}
torch::Tensor rows(torch::Tensor x,int n){
 auto y=at::zeros({x.size(0),4},x.options());
 for(int j=0;j<n;++j){
  auto row=y.select(0,j);
  copy_row<<<1,4>>>(x.data_ptr<float>()+j*4,row.data_ptr<float>());
 }
 return y;
}"""


class LocalFactory(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.script = root / "setup.py"
        self.src = root / "src"
        self.src.mkdir()
        for file in ["a.cpp", "b.cu", ".a.cpp", "c.py"]:
            (self.src / file).touch()
        self.script.write_text(BUILD)

    def test_globs(self):
        result = declaration(self.script, "new_ext")
        self.assertEqual(result["sources"], ["src/a.cpp", "src/b.cu"])
        self.assertEqual(result["include_dirs"], ["src"])
        self.assertIsNone(declaration(self.script, "missing"))

    def test_disallowed_builds(self):
        for bad in (
            BUILD.replace('"src"', '".."'),
            BUILD.replace("glob.glob", "run"),
            BUILD.replace("*.cu", "**/*.cu"),
            BUILD.replace("include_dirs=[src]", 'include_dirs=["../escape"]'),
            BUILD.replace("torch.cuda.is_available()", "unknown()"),
        ):
            self.script.write_text(bad)
            with self.assertRaises(Unsupported):
                declaration(self.script, "new_ext")

    def test_symlink(self):
        (self.src / "link.cu").symlink_to(self.script)
        with self.assertRaises(Unsupported):
            declaration(self.script, "new_ext")


@unittest.skipUnless(
    torch.backends.mps.is_available()
    and shutil.which("clang++")
    and importlib.util.find_spec("llvmlite"),
    "Needs MPS and Clang",
)
class MPS(unittest.TestCase):
    @torch.inference_mode()
    def test_counted_loop(self):
        op = resolve(HOST, CUDA, None, {}).apply
        x = torch.randn(4, 4, device="mps")
        ref = x.clone()
        y = op(x, 3)
        torch.testing.assert_close(y[:3], ref[:3] + 1)
        self.assertEqual(y[-1].abs().max().item(), 0)
        for n in [-1, 5, 1025]:
            with self.assertRaises(Unsupported):
                op(x, n)
        for bad in [
            CUDA.replace("j*4", "j*4+16"),
            CUDA.replace("j*4", "j*4-1"),
            CUDA.replace("++j", "--j"),
            CUDA.replace("auto row", "j=0;auto row"),
            CUDA.replace("y.select", "x.select"),
        ]:
            with self.assertRaises(Unsupported):
                resolve(HOST, bad, None, {}).apply(x, 2)
        torch.testing.assert_close(x, ref)

    @torch.inference_mode()
    def test_class_stream(self):
        from metalport import cupy_ops as cp
        from metalport.placement import resident_owner

        with use_compiler(), metalport.enable("mps") as state:
            op = cp.cuda.compile_with_cache(
                'extern "C" __global__ void f(int n,int *out){out[threadIdx.x]=n;}'
            ).get_function("f")
            y = torch.zeros(8, device="mps", dtype=torch.int32)
            owner = resident_owner(y)

            class Stream:
                ptr = state.current_queue()

            op((1,), (8,), (4, owner), stream=Stream)
            for args in [(2**31, owner), (4, 123), (False, owner)]:
                with self.assertRaises(Unsupported):
                    op((1,), (8,), args, stream=Stream)
            Stream.ptr = 0
            with self.assertRaises(Unsupported):
                op((1,), (8,), (7, owner), stream=Stream)
            self.assertEqual(y.tolist(), [4] * 8)

    @torch.inference_mode()
    def test_softcap_before_bias(self):
        from metalport.compiler.hf_backend import flex

        with use_compiler(), metalport.enable("mps"):
            model = torch.nn.Identity().eval()
            q = torch.randn(2, 4, 5, 32, device="mps")
            for heads in (2, 4):
                k, v = torch.randn(2, 2, heads, 13, 32, device="mps")
                bias = torch.randn(2, 4, 5, 13, device="mps")
                bias[..., 1] = -1e9
                bias[..., 3] = -torch.inf
                y, _ = flex(model, q, k, v, bias, softcap=0.75)
                scores = (
                    q.cpu()
                    @ k.cpu().repeat_interleave(4 // heads, 1).transpose(-1, -2)
                    * 32**-0.5
                )
                ref = (0.75 * torch.tanh(scores / 0.75) + bias.cpu()).softmax(
                    -1
                ) @ v.cpu().repeat_interleave(4 // heads, 1)
                torch.testing.assert_close(
                    y.cpu(), ref.transpose(1, 2), atol=1e-5, rtol=1e-5
                )
            for cap in [0, True, -1, float("inf"), float("nan")]:
                with self.assertRaises(Unsupported):
                    flex(model, q, k, v, bias, softcap=cap)


class VectorMetadata(unittest.TestCase):
    def test_flags(self):
        from metalport.compiler.extension import build_flags

        for target in ("compute", "sm"):
            spec = build_flags(
                dict(
                    extra_cflags=["-std=c++11"],
                    extra_cuda_cflags=["-gencode", f"arch=compute_70,code={target}_70"],
                )
            )
            self.assertEqual(set(spec.values()), {""})
        for flags in (
            ["-gencode"],
            ["-gencode", "arch=compute_80,code=sm_86"],
            ["-gencode", "-DUNEXPECTED=1"],
        ):
            with self.assertRaises(Unsupported):
                build_flags(dict(extra_cuda_cflags=flags))
        with self.assertRaises(Unsupported):
            build_flags(dict(extra_cflags=["-std=c++11", "-std=c++17"]))

    def test_pasting(self):
        from metalport.compiler.extension import unit

        unit("#define WIDTH(x) (x##_stride.w)")
        for body in (
            "x##_call",
            "x##_stride.whatever",
            "unknown##_stride.x",
            "x##_stride.x##a",
        ):
            with self.assertRaises(Unsupported):
                unit("#define WIDTH(x) " + body)

    @unittest.skipUnless(
        torch.backends.mps.is_available()
        and shutil.which("clang++")
        and importlib.util.find_spec("llvmlite"),
        "Needs MPS and Clang",
    )
    @torch.inference_mode()
    def test_bool_and_lanes(self):
        host = """int fetch(torch::Tensor&, bool);
        PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("apply",&fetch);}"""
        device = """
        __global__ void run(int* output,const long4 dims,bool reverse){
            output[0]=reverse ? dims.w : dims.x;
            output[1]=reverse ? dims.z : dims.y;
        }
        int fetch(torch::Tensor &out,bool reverse){
            const long4 dims=make_long4(out.size(0),-7,8,out.stride(0));
            run<<<1,1>>>(out.data_ptr<int>(),dims,reverse);
            return 1;
        }
        """
        op = resolve(host, device, None, {}).apply
        out = torch.zeros(2, dtype=torch.int32, device="mps")
        for flag, r in ((False, [2, -7]), (True, [1, 8])):
            self.assertEqual(op(out, flag), 1)
            self.assertEqual(out.tolist(), r)
        with self.assertRaises(Unsupported):
            op(out, 1)
