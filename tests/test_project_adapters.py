"""Regression coverage independent of the external projects and checkpoints."""

from importlib.util import find_spec
import shutil
import tempfile
import unittest
from types import SimpleNamespace

import torch
from torch import distributed as dist

import metalport
from metalport.compiler import use_compiler
from metalport.compiler.adapters import coo, select, LigerRMSNormFunction
from metalport.compiler.extension import resolve, unit
from metalport.compiler.frontend import _source
from metalport.runtime import Unsupported


HOST = """
void project(int n, float* src, float* dst);
void run(int64_t n, torch::Tensor &x, torch::Tensor &y) {
    project(n, x.data_ptr<float>(), y.data_ptr<float>());
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("run", &run);}
"""
DEVICE = """
#include <assert.h>
__global__ void project_gpu(const float* x,float* y,int n) {
    int i=threadIdx.x;
    if(i<n) y[i]=x[i]+2.0f;
}
void project(int n, float* src, float* dst) {
    project_gpu<<<1,min(n,32)>>>(src,dst,n);
    assert(n!=7);
}
"""
READY = find_spec("llvmlite") and shutil.which("clang++")
MPS = torch.backends.mps.is_available()


class ProjectTests(unittest.TestCase):
    def test_directives(self):
        _source("#define STEP(a) ((a)+1)\n#define LOW (-1e20)")
        _source("#define STEP(a) ((a)+1)\r\n#define LOW (-1e20)\r\n")
        unit("#define STEP(a) ((a)+1)\r\n__global__ void k(){}\r\n")
        for tail in (
            "#include <private.h>",
            "##",
            '_Pragma("once")',
            "__has_include(<private.h>)",
            "%:include",
            "\\\n#include <private.h>",
            "\\ \n#include <private.h>",
        ):
            with self.assertRaises(Unsupported):
                _source("#define STEP(a) " + tail)
        for bad in (
            '%\\ \n:include "/nonexistent"',
            '%\\\t\n:include "/nonexistent"',
            '_\\ \nPragma("once")',
            "#define F() 1\r#include <private.h>",
            "int x;\r#include <private.h>",
        ):
            with self.assertRaises(Unsupported):
                _source(bad)
            with self.assertRaises(Unsupported):
                unit(bad)
        with self.assertRaises(Unsupported):
            unit("#define F() #include <private.h>")

    def test_flags(self):
        with self.assertRaises(Unsupported):
            resolve(HOST, DEVICE, None, dict(extra_cuda_cflags=["--maxrregcount 42 -include path"]))

    def test_single_rank_is_scoped(self):
        state = SimpleNamespace(device="mps", training=False)
        with use_compiler():
            init = select(dist.init_process_group, state)
            with self.assertRaises(Unsupported):
                init("nccl", rank=0, world_size=2)
            self.assertIs(select(dist.is_initialized, state), dist.is_initialized)
            init("nccl", rank=0, world_size=1)
            self.assertTrue(select(dist.is_initialized, state)())
            self.assertFalse(dist.is_initialized())
            self.assertEqual(select(dist.get_world_size, state)(), 1)
            self.assertEqual(select(dist.get_rank, state)(), 0)
        self.assertIs(select(dist.is_initialized, state), dist.is_initialized)

    @unittest.skipUnless(MPS and READY, "Needs Apple GPU and CUDA frontend")
    @torch.inference_mode()
    def test_staged_writes(self):
        op = resolve(
            HOST, DEVICE, None, dict(extra_cuda_cflags=["--maxrregcount 60", "-res-usage"])
        )
        with use_compiler(), metalport.enable("mps"):
            x = torch.arange(8, device="mps", dtype=torch.float32)
            y = torch.full_like(x, -1)
            with self.assertRaisesRegex(Unsupported, "precondition"):
                op.run(7, x, y)
            self.assertTrue(y.eq(-1).all())
            with self.assertRaisesRegex(Unsupported, "Aliased"):
                op.run(8, x, x.view(-1))
            self.assertIsNone(op.run(8, x, y))
            torch.testing.assert_close(y, x + 2)

    @unittest.skipUnless(MPS, "Needs Apple GPU")
    @torch.inference_mode()
    def test_dense_limit_and_duplicate_coordinates(self):
        with use_compiler(), metalport.enable("mps") as state:
            i = torch.tensor([[0, 0, 1], [1, 1, 0]], device="mps")
            v = torch.tensor([2.0, 3.0, 7.0], device="mps")
            a = coo(i, v, (2, 2))
            torch.testing.assert_close(a.to_dense().cpu(), torch.tensor([[0.0, 5.0], [7.0, 0.0]]))
            with self.assertRaises(Unsupported):
                coo(i, v, (2**24, 2))
            with self.assertRaises(Unsupported):
                coo(i - 1, v, (2, 2))
            torch.testing.assert_close(
                select(torch.sparse.sum, state)(a, 1).to_dense().cpu(), torch.tensor([5.0, 7.0])
            )

    @unittest.skipUnless(MPS, "Needs Apple GPU")
    @torch.inference_mode()
    def test_rms(self):
        with use_compiler(), metalport.enable("mps"):
            x = torch.randn(2, 3, 7)
            w = torch.randn(7)
            y = LigerRMSNormFunction.apply(x.cuda(), w.cuda(), 1e-5)
            torch.testing.assert_close(y.cpu(), torch.nn.functional.rms_norm(x, (7,), w, 1e-5))

    @unittest.skipUnless(MPS and find_spec("transformers"), "Needs Apple GPU and Transformers")
    def test_transformers_cleanup(self):
        import transformers

        if not transformers.__version__.startswith("4.57."):
            self.skipTest("Requires Transformers 4.57")
        from transformers import modeling_utils as hf
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
        from metalport.compiler.hf_backend import KEY, attention

        before = hf.PreTrainedModel._check_and_adjust_attn_implementation
        precision = hf._get_dtype
        with tempfile.TemporaryDirectory() as root, use_compiler(transformers_fp32=True):
            with metalport.enable("mps", root=root), torch.inference_mode():
                self.assertIn(KEY, ALL_MASK_ATTENTION_FUNCTIONS)
                self.assertIs(hf.ALL_ATTENTION_FUNCTIONS[KEY], attention)
                x = torch.randn(1, 1, 4, 64, device="mps")
                with self.assertRaises(Unsupported):
                    attention(
                        SimpleNamespace(training=False, is_causal=True), x, x, x, torch.ones(4)
                    )
            self.assertNotIn(KEY, ALL_MASK_ATTENTION_FUNCTIONS)
            self.assertNotIn(KEY, hf.ALL_ATTENTION_FUNCTIONS)
            self.assertIs(hf.PreTrainedModel._check_and_adjust_attn_implementation, before)
            self.assertIs(hf._get_dtype, precision)
