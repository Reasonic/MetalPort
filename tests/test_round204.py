"""Compiler boundaries for typed fields, argument packing and conditional reads."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import importlib.util
import shutil
import torch
import metalport
from metalport.compiler import use_compiler
from metalport.compiler.project import resolve_project
from metalport.compiler.raw import raw_entry
from metalport.extension_ops import load
from metalport.indexed import segment_coo
from metalport.runtime import Unsupported

FIXTURE = Path(__file__).resolve().parents[1] / "validation/round144/stateful"


def fixture(root, statement="gain = g; bias = b;"):
    cpp, cu = root / "bindings.cpp", root / "operators.cu"
    cu.write_bytes((FIXTURE / cu.name).read_bytes())
    original = (FIXTURE / cpp.name).read_text()
    cpp.write_text(
        original.replace(
            "    torch::Tensor forward",
            "    void update(float g, torch::Tensor b) { "
            + statement
            + " }\n    torch::Tensor forward",
        ).replace(
            '.def("affine"',
            '.def("replace", &Projection::update)\n        .def("affine"',
        )
    )
    return [cpp, cu]


SELECT = """define ptx_kernel void @choose(ptr %0, ptr %1, ptr %2, i32 %3) {
  %5 = icmp ne i32 %3, 0
  %6 = select i1 %5, ptr %0, ptr %1
  %7 = load float, ptr %6, align 4
  store float %7, ptr %2, align 4
  ret void
}
"""


@unittest.skipUnless(
    shutil.which("clang++") and importlib.util.find_spec("llvmlite"),
    "requires compiler",
)
class Compiler(unittest.TestCase):
    def test_select_only_loads(self):
        program = raw_entry(SELECT, "choose")
        self.assertEqual(program.parameters[:2], (("read", "float"), ("read", "float")))
        with self.assertRaises(Unsupported):
            raw_entry(
                SELECT.replace("store float %7, ptr %2", "store float %7, ptr %6"),
                "choose",
            )

    def test_setter_limits(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            resolve_project(fixture(root), {})
            for bad in (
                "gain += g; bias = b;",
                "gain = g; gain = g;",
                "gain = g + 1; bias = b;",
                "gain = g;",
            ):
                with self.subTest(bad=bad), self.assertRaises(Unsupported):
                    resolve_project(fixture(root, bad), {})

    @torch.inference_mode()
    def test_sorted_segments(self):
        for device in ("cpu", "mps") if torch.backends.mps.is_available() else ("cpu",):
            data = torch.arange(12, dtype=torch.float32, device=device).view(4, 3)
            index = torch.tensor([0, 1, 1, 3], device=device)
            out = data.new_zeros((5, 3))
            self.assertIs(segment_coo(data, index, out), out)
            ref = torch.zeros(5, 3).index_add_(0, index.cpu(), data.cpu())
            torch.testing.assert_close(out.cpu(), ref)
            with self.assertRaises(Unsupported):
                segment_coo(data, index.flip(0), out)
            torch.testing.assert_close(out.cpu(), ref)

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    @torch.inference_mode()
    def test_transactional_update(self):
        with TemporaryDirectory() as temp, use_compiler():
            root = Path(temp)
            files = list(map(str, fixture(root)))
            with metalport.enable("mps", root=root):
                mod = load("fields_cuda", files)
                x = torch.arange(33, device="mps", dtype=torch.float32)
                obj = mod.Projection(x.clone(), 1.0)
                other = mod.Projection(x.clone(), 1.0)
                obj.replace(3.0, x + 1.0)
                for args in ((1.0, x.cpu()), (float("inf"), x), (1.0,), (True, x)):
                    with self.assertRaises(Unsupported):
                        obj.replace(*args)
                torch.testing.assert_close(obj.affine(x).cpu(), 4 * x.cpu() + 1.0)
                torch.testing.assert_close(other.affine(x).cpu(), 2 * x.cpu())
            with metalport.enable("mps", root=root), self.assertRaises(Unsupported):
                obj.replace(3.0, x)

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    @torch.inference_mode()
    def test_scalar_reference_guard(self):
        from metalport import cupy_ops as cp

        code = 'extern "C" __global__ void scalar(const int& n, int *y){y[0]=n;}'
        with use_compiler(), metalport.enable("mps"):
            kernel = cp.RawKernel(code, "scalar")
            out = cp.zeros((1,), dtype=cp.int32)
            kernel((1,), (1,), (cp.asarray(-7), out))
            for value in (2**31, -(2**31) - 1, [2]):
                with self.assertRaises(Unsupported):
                    kernel((1,), (1,), (cp.asarray(value), out))
            pointer = cp.RawKernel(
                code.replace("& n", "* n").replace("=n;", "=*n;"), "scalar"
            )
            with self.assertRaises(Unsupported):
                pointer((1,), (1,), (cp.asarray(7), out))
            self.assertEqual(cp.asnumpy(out).tolist(), [-7])
