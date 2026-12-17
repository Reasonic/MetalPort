"""Cross-project coverage for extension discovery, mixed launches and masks."""

from collections import namedtuple
from importlib.util import find_spec
from pathlib import Path
import shutil
import tempfile
import unittest

import torch
import metalport
from metalport.compiler import use_compiler, cuda
from metalport.compiler.extension import resolve, unit
from metalport.compiler.project import declaration, resolve_project
from metalport.runtime import Unsupported
from validation.round122.host import HOST, CPP, DEVICE


SPEC = """from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension
import glob
import os.path as osp
folder=osp.join('pkg','src')
sources=glob.glob(osp.join(folder,'*.cpp'))+glob.glob(osp.join(folder,'*.cu'))
raise RuntimeError('never execute setup')
setup(ext_modules=[CUDAExtension(name='pkg._C',sources=sources,
    include_dirs=[osp.join('pkg','headers')],extra_compile_args={'nvcc':['-O3','-Xfatbin','-compress-all']})])
"""
ACCEL = (
    torch.backends.mps.is_available()
    and shutil.which("clang++")
    and find_spec("llvmlite")
)


class Package(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        r = self.root = Path(tmp.name).resolve()
        self.path = r / "setup.py"
        self.path.write_text(SPEC)
        src = r / "pkg/src"
        src.mkdir(parents=True)
        inc = r / "pkg/headers"
        inc.mkdir()
        (inc / "entry.h").write_text(CPP)
        (src / "api.cpp").write_text(
            '#include "entry.h"\nPYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("apply",&apply);}'
        )
        (src / "op.cu").write_text(
            DEVICE + HOST.replace("auto y=", "x=x.contiguous(); auto y=")
        )
        self.files = list(src.iterdir())

    def test_build_program_limits(self):
        self.assertEqual(
            declaration(self.path, "pkg._C")["sources"],
            ["pkg/src/api.cpp", "pkg/src/op.cu"],
        )
        for change in [
            SPEC.replace("*.cu", "**/*.cu"),
            SPEC.replace("'pkg','src'", "'..','src'"),
            SPEC.replace(
                "raise RuntimeError", "sources.append('z.cu')\nraise RuntimeError"
            ),
            SPEC.replace("glob.glob", "glob.exec"),
            SPEC.replace("sources=sources", "sources=eval('sources')"),
        ]:
            self.path.write_text(change)
            with self.assertRaises(Unsupported):
                declaration(self.path, "pkg._C")
        self.path.write_text(SPEC)
        (self.root / "pkg/src/x.cu").symlink_to(self.files[0])
        with self.assertRaises(Unsupported):
            declaration(self.path, "pkg._C")
        for item in [self.root.parent, self.root / "absent"]:
            with self.assertRaises(Unsupported):
                resolve_project(self.files, dict(extra_include_paths=[item]))

    def test_continuation_limits(self):
        for src in [
            "#inc\\\nlude <other.h>",
            "#define A(x) x \\\n ## token",
            '#define A(x) x \\\n _Pragma("bad")',
        ]:
            with self.assertRaises(Unsupported):
                unit(src)

    @unittest.skipUnless(ACCEL, "Needs MPS and Clang")
    def test_nested_package_and_strides(self):
        from metalport.compat import run_script

        driver = self.root / "run.py"
        driver.write_text("""import pkg._C as extension
import torch
x=torch.arange(66,dtype=torch.float32,device="cuda").view(6,11).t()
assert torch.equal(extension.apply(x),x*x-.125)
""")
        with use_compiler():
            for mode in ("dynamic", "source"):
                result = run_script(driver, [], root=self.root, placement=mode)
                self.assertEqual(result["calls"]["compiler/project_extension"], 1)


@unittest.skipUnless(ACCEL, "Needs MPS and Clang")
class Transfer(unittest.TestCase):
    @torch.inference_mode()
    def test_widened_indices(self):
        from metalport.compiler import from_llvm

        # Sign extension differs from zero extension only for negative
        # inputs. A mixed-width shuffle broadcasts each thread's value.
        ir = """define ptx_kernel void @index(ptr addrspace(1) %x,ptr addrspace(1) %y,
                     ptr addrspace(1) %s,ptr addrspace(1) %t) {
          %idx=call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
          %a=getelementptr i32,ptr addrspace(1) %x,i32 %idx
          %b=getelementptr i32,ptr addrspace(1) %y,i32 %idx
          %v=load i32,ptr addrspace(1) %a
          %pair=insertelement <2 x i32> poison,i32 %v,i32 0
          %p=shufflevector <2 x i32> %pair,<2 x i32> poison,<16 x i32> zeroinitializer
          %signed=sext <16 x i32> %p to <16 x i64>
          %unsigned=zext <16 x i32> %p to <16 x i64>
          %neg=icmp slt <16 x i64> %signed,%unsigned
          %bit=extractelement <16 x i1> %neg,i32 15
          %out=zext i1 %bit to i32
          store i32 %out,ptr addrspace(1) %b
          ret void
        }
        declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()"""
        op = from_llvm(ir, "index", triton_warps=1)
        x = torch.tensor(
            [-(2**31), -1, 0, 2**31 - 1] * 8, dtype=torch.int32, device="mps"
        )
        y = torch.empty_like(x)
        op.launch((1,), (32,), (x, y), full=True)
        self.assertEqual(y.tolist(), [1, 1, 0, 0] * 8)

    @torch.inference_mode()
    def test_raw_stride_and_stream(self):
        x = torch.ones(3, 4, device="mps").t()
        with self.assertRaises(Unsupported):
            resolve(CPP, DEVICE + HOST, ["apply"], {}).apply(x)
        bad = HOST.replace("/64,64>>>", "/64,64,0,nullptr>>>")
        with self.assertRaises(Unsupported):
            resolve(CPP, DEVICE + bad, ["apply"], {}).apply(x.contiguous())

    @torch.inference_mode()
    def test_order_and_bounds(self):
        source = """extern "C" __global__ void __launch_bounds__(8) order(const float *x,int *y){
        int i=threadIdx.x; double a=x[i]; double ceiling=1e40;
        y[i]=a<ceiling ? (a<=1e-3?1:2):3;
        }"""
        k = cuda(source, "order")
        self.assertEqual(k.max_threads, 8)
        x = torch.tensor(
            [float("inf"), float("-inf"), float("nan"), 1e-3, 0.00099, 0.0, 3e38, 5.0],
            device="mps",
        )
        y = torch.zeros_like(x, dtype=torch.int32)
        k.launch((1,), (8,), (x, y), full=True)
        self.assertEqual(y.tolist(), [3, 1, 3, 2, 1, 1, 2, 2])
        with self.assertRaises(Unsupported):
            k.launch((1,), (9,), (x, y))
        with self.assertRaises(Unsupported):
            cuda(source.replace("a<ceiling", "(a*a)<ceiling"), "order")

    @torch.inference_mode()
    def test_mixed_launch_guards(self):
        from metalport import cupy_ops as cp
        from metalport.placement import resident_owner

        with use_compiler(), metalport.enable("mps") as state:
            stream = namedtuple("Stream", "ptr")
            src = 'extern "C" __global__ void f(int n,int *out){out[threadIdx.x]=n;}'
            op = cp.RawKernel(src, "f")
            y = torch.zeros(8, dtype=torch.int32, device="mps")
            ref = resident_owner(y)
            op((1,), (8,), (cp.int32(3), ref), stream=stream(state.current_queue()))
            for params, queue in [
                ((cp.int32(4), ref), stream(0)),
                ((4, ref), None),
                ((ref, ref), None),
                ((ref, 123), None),
            ]:
                with self.assertRaises(Unsupported):
                    op((1,), (8,), params, stream=queue)
            with self.assertRaises(Unsupported):
                cp.cuda.Device(1)
        with use_compiler(), metalport.enable("mps"):
            with self.assertRaises(Unsupported):
                op((1,), (8,), (cp.int32(4), ref))
        self.assertEqual(y.tolist(), [3] * 8)

    @torch.inference_mode()
    def test_flex_bias_and_guards(self):
        from metalport.compiler.hf_backend import flex

        with use_compiler(), metalport.enable("mps"):
            model = torch.nn.Identity().eval()
            q = torch.randn(2, 4, 5, 32, device="mps")
            k, v = [torch.randn(2, 2, 13, 32, device="mps") for _ in range(2)]
            bias = torch.randn(2, 4, 5, 13, device="mps")
            y, _ = flex(model, q, k, v, bias)
            ref = torch.nn.functional.scaled_dot_product_attention(
                q.cpu(), k.cpu(), v.cpu(), attn_mask=bias.cpu(), enable_gqa=True
            )
            torch.testing.assert_close(
                y.cpu(), ref.transpose(1, 2), atol=1e-5, rtol=1e-5
            )
            for mask in [None, bias[:, :, :, :-1], bias.cpu()]:
                with self.assertRaises(Unsupported):
                    flex(model, q, k, v, mask)
            with self.assertRaises(Unsupported):
                flex(model, q, k, v, bias, dropout=0.1)


class ConfigurationGrid(unittest.TestCase):
    def test_config_factory(self):
        from metalport.compiler import compile_triton

        source = """from example import PLATFORM, extras
def grid():
    if PLATFORM:
        blocks=[16,32]
    else:
        blocks=[64,128,256]
    return [triton.Config({'B':b},num_warps=2) for b in blocks]
@triton.autotune(configs=grid(),key=['x'],**extras)
@triton.jit
def op(x,B:tl.constexpr):
    pass
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "kernel.py"

            def tune(src, **settings):
                p.write_text(src)
                return compile_triton(
                    p, "op", command=["unused"], tuning_globals=settings
                )

            op = tune(source, PLATFORM=False, extras={})
            self.assertEqual([cfg["B"] for cfg in op.configs], [64, 128, 256])
            for bad in (
                source.replace("blocks=[16,32]", "blocks=discover()"),
                source.replace("for b in blocks", "for b in blocks if unknown()"),
                source.replace("blocks=[16,32]", "blocks=[0]"),
            ):
                with self.assertRaises(Unsupported):
                    tune(bad, PLATFORM=True, extras={})
            with self.assertRaises(Unsupported):
                tune(source, PLATFORM=True, extras={"reset_to_zero": ["x"]})
            with self.assertRaises(Unsupported):
                tune(source, extras={})
