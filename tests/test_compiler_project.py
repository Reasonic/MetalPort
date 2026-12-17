"""Transfer tests for declarative packages, storage bounds and host linking."""

from importlib.util import find_spec
from pathlib import Path
import shutil
import tempfile
import unittest

import torch
from metalport.compiler import cuda, use_compiler
from metalport.compiler.headers import expand
from metalport.compiler.project import declaration, load_declared, resolve_project
from metalport.compiler.extension import resolve
from metalport.runtime import Unsupported

MANIFEST = """from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension
raise RuntimeError("must never be executed")
setup(ext_modules=[CUDAExtension(name="sample_backend",
    sources=["api.cpp","layers/impl.cpp","layers/gpu.cu"],
    extra_compile_args={"cxx":["-g","-DTAG=7"], "nvcc":["-O2","-DLANES=64"]})])
"""
HOST = """#include "op.h"
void launch(int, const float*, float*);
void apply(torch::Tensor a, torch::Tensor b){
    TORCH_CHECK(a.numel()>=TAG);
    launch(a.numel(),a.data_ptr<float>(),b.data_ptr<float>());
}
"""
GPU = """#include "../sizes.h"
__global__ void apply_dev(int n, const float* a,float* b){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n) b[i]=a[i]+1.f;
}
void launch(int n, const float* a, float* b){
    switch(n%2) {
    case 0: apply_dev<<<BLOCKS(n),LANES>>>(n,a,b); break;
    default: apply_dev<<<BLOCKS(n),LANES>>>(n,a,b);
    }
}"""


class Project(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = r = Path(tmp.name).resolve()
        (r / "layers").mkdir()
        self.files = [r / "api.cpp", r / "layers/impl.cpp", r / "layers/gpu.cu"]
        (r / "setup.py").write_text(MANIFEST)
        (r / "sizes.h").write_text(
            "#ifndef _SIZES_H\n#define _SIZES_H\n#define BLOCKS(n) ((n+LANES-1)/LANES)\n#endif\n"
        )
        (r / "layers/op.h").write_text("void apply(torch::Tensor a, torch::Tensor b);")
        self.files[0].write_text(
            '#include "layers/op.h"\nPYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("add",&apply);}'
        )
        self.files[1].write_text(HOST)
        self.files[2].write_text(GPU)

    def test_no_setup_execution(self):
        p = self.root / "setup.py"
        self.assertEqual(
            declaration(p, "sample_backend")["sources"][1], "layers/impl.cpp"
        )
        self.assertIsNone(declaration(p, "other"))
        p.write_text(MANIFEST.replace('["api.cpp",', "[discover(),"))
        with self.assertRaises(Unsupported):
            declaration(p, "sample_backend")

    def test_project_bounds(self):
        r = self.root
        for path in ("../../other.h", "../layers/../../other.h", "../link.h"):
            if path == "../link.h":
                (r / "link.h").symlink_to(r / "sizes.h")
            with self.assertRaises(Unsupported):
                expand(self.files[2], f'#include "{path}"', root=r)
        for name in ("../escape.cpp", "/tmp/out.cpp", "layers/../api.cpp"):
            (r / "setup.py").write_text(MANIFEST.replace("api.cpp", name))
            with self.assertRaises(Unsupported):
                load_declared(r, r, "sample_backend")

    @unittest.skipUnless(
        shutil.which("clang++") and find_spec("llvmlite"), "Needs LLVM"
    )
    def test_missing_duplicate_and_mismatched(self):
        options = {"extra_cuda_cflags": ["-DLANES=64"], "extra_cflags": ["-DTAG=7"]}
        for impl in (
            HOST.replace("void apply(", "void other("),
            HOST.replace("void launch(int,", "void launch(unsigned int,"),
        ):
            self.files[1].write_text(impl)
            with self.assertRaises(Unsupported):
                resolve_project(self.files, options)
        self.files[1].write_text(HOST)
        duplicate = self.root / "layers/another.cpp"
        duplicate.write_text(HOST)
        with self.assertRaises(Unsupported):
            resolve_project([*self.files, duplicate], options)
        self.files[2].write_text(GPU.replace(" break;", ""))
        with self.assertRaisesRegex(Unsupported, "fallthrough"):
            resolve_project(self.files, options)

    @unittest.skipUnless(
        torch.backends.mps.is_available()
        and shutil.which("clang++")
        and find_spec("llvmlite"),
        "Needs Metal compiler",
    )
    def test_declared_project(self):
        from metalport.compat import run_script

        r = self.root
        driver = r / "test.py"
        driver.write_text("""import sample_backend as backend
import torch
for n in (70,71):
    x=torch.cuda.FloatTensor(list(range(n)))
    y=torch.cuda.FloatTensor(n)
    backend.add(x,y)
    assert torch.equal(y,x+1)
""")
        with use_compiler():
            for placement in ("dynamic", "source"):
                report = run_script(driver, [], root=r, placement=placement)
                self.assertEqual(report["calls"]["compiler/project_extension"], 1)
                self.assertEqual(report["calls"]["compiler/llvm_metal"], 2)


@unittest.skipUnless(
    torch.backends.mps.is_available()
    and shutil.which("clang++")
    and find_spec("llvmlite"),
    "Needs MPS and LLVM",
)
class Storage(unittest.TestCase):
    @torch.inference_mode()
    def test_private_array_bounds(self):
        source = """__global__ void gather(const int *x, int *y,int n,int j){
            int data[24];
            int i=threadIdx.x;
            for(int k=0;k<n;k++) data[k]=x[i]+k;
            y[i]=data[j];
        }"""
        f = cuda(source, "gather")
        x = torch.arange(32, dtype=torch.int32, device="mps")
        y = torch.zeros_like(x)
        f.launch((1,), (32,), (x, y, 24, 17), full=True)
        self.assertTrue(torch.equal(y, x + 17))
        for n, j in [(3, 4), (24, 24), (25, 1), (24, -1)]:
            with self.assertRaises(Unsupported):
                f.launch((1,), (32,), (x, y, n, j), full=True)
            self.assertTrue(torch.equal(y, x + 17))
        with self.assertRaises(Unsupported):
            cuda(source.replace("[24]", "[4097]"), "gather")

    @torch.inference_mode()
    def test_spill_isolation(self):
        f = cuda(
            """__global__ void flip(int *out){
            __shared__ int buf[4096];
            int i=threadIdx.x;
            buf[4000+i]=blockIdx.x*32+i;
            __syncthreads();
            out[blockIdx.x*32+i]=buf[4031-i];
        }""",
            "flip",
        )
        self.assertEqual(f.scratch_words, 8192)
        y = torch.zeros(3, 32, device="mps", dtype=torch.int32)
        f.launch((3,), (32,), (y,), full=True)
        self.assertTrue(torch.equal(y.cpu(), torch.arange(96).view(3, 32).flip(1)))
        with self.assertRaisesRegex(Unsupported, "scratch"):
            f.launch((2049,), (32,), (y,))

    @torch.inference_mode()
    def test_transaction_with_status(self):
        src = """__global__ void write(float *x){x[threadIdx.x]=1.f;}
        int run(torch::Tensor a,torch::Tensor b){
            write<<<1,32>>>(a.data<float>());
            write<<<1,32>>>(b.data<float>());
            if(cudaGetLastError()!=cudaSuccess) return 0;
            return 1;
        }"""
        f = resolve("int run(torch::Tensor a,torch::Tensor b);", src, ["run"], {}).run
        a = torch.zeros(32, device="mps")
        b = torch.zeros(31, device="mps")
        for invalid in [a, b]:
            with self.assertRaises(Unsupported):
                f(a, invalid)
            self.assertFalse(a.any().item())
            self.assertFalse(b.any().item())
        b = torch.zeros_like(a)
        self.assertEqual(f(a, b), 1)
        self.assertTrue(torch.equal(a, b) and a.all().item())

    @torch.inference_mode()
    def test_simd_votes_and_partial_groups(self):
        kernel = cuda(
            """__global__ void vote(int *out,int active,int stop){
            __shared__ int buf[128];
            int i=threadIdx.x;
            if(i>=active) return;
            buf[i]=i;
            __syncthreads();
            int r=buf[active-i-1];
            if(i>=stop) return;
            __syncthreads();
            out[i]=r;
        }""",
            "vote",
        )
        for lanes, active in [(17, 17), (77, 65), (128, 33), (128, 97)]:
            y = torch.full((lanes,), -1, dtype=torch.int32, device="mps")
            kernel.launch((1,), (lanes,), (y, active, active))
            expected = torch.full((lanes,), -1, dtype=torch.int32)
            expected[:active] = torch.arange(active).flip(0)
            self.assertTrue(torch.equal(y.cpu(), expected))
            for stop in (1, min(32, active - 1)):
                y.fill_(42)
                with self.assertRaisesRegex(Unsupported, "divergent"):
                    kernel.launch((1,), (lanes,), (y, active, stop))
                self.assertTrue(torch.all(y == 42))
