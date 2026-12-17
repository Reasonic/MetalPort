"""Regression checks for source-linked classes, optional buffers and half atomics."""

from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import importlib.util
import unittest

import torch
import metalport
from metalport.compiler import use_compiler
from metalport.compiler.project import resolve_project
from metalport.compiler.specialize import nullable
from metalport.runtime import Unsupported

FIXTURE = Path(__file__).resolve().parents[1] / "validation/round144/stateful"


class Specialization(unittest.TestCase):
    def test_nullable_is_local(self):
        text = """define ptx_kernel void @unused(ptr %0) {
 ret void
}
define ptx_kernel void @optional(ptr %0) {
 %2 = icmp eq ptr %0, null
 ret void
}
"""
        self.assertTrue(nullable(text, "optional"))
        self.assertFalse(nullable(text, "unused"))
        self.assertFalse(nullable(text, "missing"))


@unittest.skipUnless(
    shutil.which("clang++") and importlib.util.find_spec("llvmlite"),
    "requires compiler",
)
class Extension(unittest.TestCase):
    def test_reject_class_side_effects(self):
        original = (FIXTURE / "bindings.cpp").read_text()
        with TemporaryDirectory() as d:
            cpp = Path(d) / "bindings.cpp"
            cu = Path(d) / "operators.cu"
            shutil.copyfile(FIXTURE / cu.name, cu)
            for old, new in [
                ("offset(k) {}", "offset(k) { ++offset; }"),
                ("offset(k)", "offset(k+1)"),
                ("int offset;", "mutable int offset;"),
                ("const { return rotate", "{ return rotate"),
                ("offset(k) {}", "offset(k) {} ~Shift() {}"),
            ]:
                with self.subTest(new=new), self.assertRaises(Unsupported):
                    cpp.write_text(original.replace(old, new))
                    resolve_project([cpp, cu], {})

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    @torch.inference_mode()
    def test_jit_session(self):
        from metalport.extension_ops import load

        with use_compiler(), metalport.enable("mps", root=FIXTURE):
            m = load(
                "stateful_cuda",
                [str(FIXTURE / f) for f in ("bindings.cpp", "operators.cu")],
            )
            x = torch.arange(17, dtype=torch.float32, device="mps")
            obj = m.Roll(3)
            torch.testing.assert_close(obj.forward(x).cpu(), x.cpu().roll(-3))
            with self.assertRaises(Unsupported):
                m.Roll(True)
        with (
            use_compiler(),
            metalport.enable("mps", root=FIXTURE),
            self.assertRaises(Unsupported),
        ):
            obj.forward(x)

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    @torch.inference_mode()
    def test_odd_half_atomic(self):
        from metalport import cupy_ops as cp

        with use_compiler(), metalport.enable("mps"):
            op = cp.RawKernel(
                'extern "C" __global__ void bump(half *x) { atomicAdd(x+threadIdx.x, half(1)); }',
                "bump",
            )
            x = torch.zeros(5, dtype=torch.half, device="mps")
            op((1,), (3,), (x[1:-1],))
            with self.assertRaisesRegex(Unsupported, "out of bounds"):
                op((1,), (4,), (x[1:-1],))
            self.assertEqual(x.cpu().tolist(), [0, 1, 1, 1, 0])
