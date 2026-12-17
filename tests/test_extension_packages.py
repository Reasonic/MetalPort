"""Package discovery, allocation lifetime and typed layout regressions."""

import importlib
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import torch
import metalport
from metalport.compiler import use_compiler
from metalport.compiler.project import declaration
from metalport.compiler.build_factory import flags
from metalport.compiler.extension import resolve, build_flags
from metalport.runtime import Unsupported

SETUP = """from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension
import torch,os
raise RuntimeError('never run setup')
def make(name,module,sources,sources_cuda=[]):
    options={"cxx":[]}
    macros=[]
    if torch.cuda.is_available() or unknown():
        extension=CUDAExtension
        options["nvcc"]=["-gencode=arch=compute_86,code=sm_86"]
        macros+=[("WITH_CUDA",None)]
        sources+=sources_cuda
    else:
        raise RuntimeError
    return extension(name="{}.{}".format(module,name),sources=[os.path.join(*module.split("."),p) for p in sources],
                     define_macros=macros,extra_compile_args=options)
if __name__=="__main__":
    setup(ext_modules=[make("other","other",discovery()),make("_ext","example137",["op.cpp"],["op.cu"])])
"""
HOST = """void operation(torch::Tensor,torch::Tensor);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("apply",&operation);}"""
CUDA = """#ifdef WITH_CUDA
__global__ void copy_rows(torch::PackedTensorAccessor32<float,2> a,float* b){
 int i=threadIdx.x;
 b[i]=a[1][i]+a.stride(0)+a.size(1);
}
void operation(torch::Tensor a,torch::Tensor b){
 copy_rows<<<1,b.numel()>>>(a.packed_accessor32<float,2>(),b.data_ptr<float>());
}
#endif"""


class BuildTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.manifest = self.root / "setup.py"
        self.manifest.write_text(SETUP)

    def test_factory(self):
        spec = declaration(self.manifest, "example137._ext")
        self.assertEqual(spec["sources"], ["example137/op.cpp", "example137/op.cu"])
        self.assertEqual(
            set(build_flags(flags(spec)).values()), {"#define WITH_CUDA 1\n"}
        )
        self.assertIsNone(declaration(self.manifest, "different._ext"))

    def test_invalid_factory(self):
        for bad in (
            SETUP.replace("torch.cuda.is_available()", "is_enabled()"),
            SETUP.replace('["op.cpp"]', "[read()]"),
            SETUP.replace("macros=[]", "launch()"),
            SETUP.replace('name="{}.{}"', 'libraries=["bad"],name="{}.{}"'),
        ):
            self.manifest.write_text(bad)
            with self.assertRaises(Unsupported):
                declaration(self.manifest, "example137._ext")
        with self.assertRaises(Unsupported):
            build_flags({"extra_cuda_cflags": ["-gencode=arch=compute_86,code=sm_70"]})

    def test_recursive_tree(self):
        self.manifest.write_text("""from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension
import os
folder="src"
files=[os.path.join(base,f) for base,dirs,names in os.walk(folder) for f in names if f.endswith((".cpp",".cu"))]
setup(ext_modules=[CUDAExtension("example137._ext",files)])
""")
        folder = self.root / "src" / "inner"
        folder.mkdir(parents=True)
        (folder / "gpu.cu").touch()
        (self.root / "src" / "api.cpp").touch()
        self.assertEqual(
            declaration(self.manifest, "example137._ext")["sources"],
            ["src/api.cpp", "src/inner/gpu.cu"],
        )
        (folder / "loop").symlink_to(self.root)
        with self.assertRaises(Unsupported):
            declaration(self.manifest, "example137._ext")

    @unittest.skipUnless(
        torch.backends.mps.is_available()
        and shutil.which("clang++")
        and importlib.util.find_spec("llvmlite"),
        "Needs MPS and Clang",
    )
    @torch.inference_mode()
    def test_real_import_and_reentry(self):
        package = self.root / "example137"
        package.mkdir()
        (package / "__init__.py").write_text("from . import _ext\n")
        (package / "op.cpp").write_text(HOST)
        (package / "op.cu").write_text(CUDA)
        sys.path.insert(0, str(self.root))
        self.addCleanup(sys.path.remove, str(self.root))
        for mode in ("dynamic", "source"):
            with (
                use_compiler(),
                metalport.enable("mps", root=self.root, placement=mode),
            ):
                mod = importlib.import_module("example137")
                x = torch.arange(16, dtype=torch.float32, device="mps").view(2, 8)
                y = torch.zeros_like(x[0])
                fn = mod._ext.apply
                fn(x, y)
                torch.testing.assert_close(y, x[1] + 16)
                with self.assertRaises(Unsupported):
                    fn(x.flatten(), y)
                with self.assertRaises(Unsupported):
                    fn(x.t(), y)
            self.assertNotIn("example137._ext", sys.modules)
            self.assertNotIn("example137", sys.modules)
            with self.assertRaises(Unsupported):
                fn(x, y)
        (package / "_ext.py").write_text("value=42")
        with use_compiler(), metalport.enable("mps", root=self.root):
            self.assertEqual(importlib.import_module("example137")._ext.value, 42)
        sys.modules.pop("example137._ext")
        sys.modules.pop("example137")


@unittest.skipUnless(
    torch.backends.mps.is_available()
    and shutil.which("clang++")
    and importlib.util.find_spec("llvmlite"),
    "Needs MPS and Clang",
)
class ScratchTests(unittest.TestCase):
    @torch.inference_mode()
    def test_lifetime_and_rollback(self):
        source = """
__global__ void fill(int *p, int *out){int i=threadIdx.x; if(i<7)p[i]=i; out[i]=1;}
__global__ void consume(int *p,int *out){int i=threadIdx.x; out[i]=p[i];}
void operation(torch::Tensor x, torch::Tensor out){
 int *p=NULL;
 cudaMalloc(&p,8*sizeof(int));
 cudaMemset(p,0,8*sizeof(int));
 fill<<<1,8>>>(p,out.data_ptr<int>());
 consume<<<1,8>>>(p,out.data_ptr<int>());
 cudaFree(p);
}
"""
        x = torch.zeros(8, dtype=torch.int32, device="mps")
        y = x.clone()
        resolve(HOST, source, None, {}).apply(x, y)
        self.assertEqual(y.tolist(), [*range(7), 0])
        for bad in (
            source.replace("cudaMemset(p,0,8*sizeof(int));", ""),
            source.replace("cudaFree(p);", ""),
            source.replace("cudaFree(p);", "cudaFree(p);cudaFree(p);"),
            source.replace("consume<<<", "cudaFree(p); consume<<<"),
            source.replace("cudaFree(p);", "cudaFree(x.data_ptr<int>());"),
            source.replace("cudaMalloc(&p,8*sizeof(int))", "cudaMalloc(&p,3)"),
        ):
            y.fill_(91)
            with self.assertRaises(Unsupported):
                resolve(HOST, bad, None, {}).apply(x, y)
            self.assertTrue(torch.all(y == 91))
