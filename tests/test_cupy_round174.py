"""Check stream, optional pointer and launch ownership boundaries."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import importlib.util
import shutil

import torch
import metalport
from metalport import cupy_ops as cp
from metalport.compiler import use_compiler
from metalport.compat import transform
from metalport.runtime import Unsupported


class Planning(unittest.TestCase):
    def test_unrelated_flags(self):
        with TemporaryDirectory() as root, use_compiler():
            p = Path(root) / "model.py"
            p.write_text("""import torch
def helper(is_cuda):
    if is_cuda:
        y=torch.ones(1).cuda()
    else:
        y=torch.zeros(1)
    return y

def caller(x):
    return helper(x.is_cuda)
""")
            _, events = transform(p, package_root=Path(root))
            self.assertFalse(any("flag" in e["action"] for e in events))

    def test_pointer_name_in_unrelated_scope(self):
        with TemporaryDirectory() as root, use_compiler():
            p = Path(root) / "caller.py"
            p.write_text("""import cupy as cp
def run(src,x):
    op=cp.RawKernel(src,"run")
    op((1,),(1,),(x.data_ptr(),))

def other(op,x):
    return op((1,),(1,),(x.data_ptr(),))
""")
            scope = {}
            exec(transform(p, package_root=Path(root))[0], scope)
            x = torch.zeros(4)
            self.assertEqual(scope["other"](lambda a, b, c: c[0], x), x.data_ptr())


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class Interop(unittest.TestCase):
    @torch.inference_mode()
    def test_borrowed_pointer_attributes(self):
        with TemporaryDirectory() as root, use_compiler(), metalport.enable("mps"):
            p = Path(root) / "query.py"
            p.write_text("""import cupy as cp
def query(x):
    return cp.cuda.runtime.pointerGetAttributes(x.data.ptr)
""")
            scope = {}
            exec(transform(p, package_root=Path(root))[0], scope)
            x = cp.zeros((4,), dtype=cp.float32)
            attrs = scope["query"](x)
            self.assertEqual(attrs.device, 0)
            owner = attrs.devicePointer
            self.assertIs(owner.tensor, x._value)
            for field in ("hostPointer", "type"):
                with self.assertRaises(Unsupported):
                    getattr(attrs, field)
            for foreign in (0, x._value.data_ptr(), None, object(), x._value, cp.zeros((0,),dtype=cp.float32).data.ptr):
                with self.assertRaises(Unsupported):
                    cp.cuda.runtime.pointerGetAttributes(foreign)
        with use_compiler(), metalport.enable("mps"):
            with self.assertRaises(Unsupported):
                cp.cuda.runtime.pointerGetAttributes(owner)
            with self.assertRaises(Unsupported):
                _ = attrs.devicePointer
            with self.assertRaises(Unsupported):
                _ = attrs.device

    @torch.inference_mode()
    def test_borrowed_stream_lifetime(self):
        with use_compiler(), metalport.enable("mps") as s:
            q = cp.cuda.ExternalStream(s.current_queue())
            self.assertIs(q, cp.cuda.get_current_stream())
            ptr = q.ptr
            for invalid in (0, None, 1, object()):
                with self.assertRaises(Unsupported):
                    cp.cuda.ExternalStream(invalid)
            with self.assertRaises(Unsupported):
                cp.cuda.ExternalStream(ptr, True)
        with use_compiler(), metalport.enable("mps"):
            with self.assertRaises(Unsupported):
                cp.cuda.ExternalStream(ptr)
            with self.assertRaises(Unsupported):
                q.synchronize()

    @torch.inference_mode()
    def test_foreign_device_rejected_before_export(self):
        class Foreign:
            def __dlpack_device__(self):
                return (2, 0)

            def __dlpack__(self):
                raise AssertionError("should not request capsule")

        with use_compiler(), metalport.enable("mps"):
            with self.assertRaises(Unsupported):
                cp.from_dlpack(Foreign())

    @unittest.skipUnless(
        shutil.which("clang++") and importlib.util.find_spec("llvmlite"),
        "requires compiler",
    )
    @torch.inference_mode()
    def test_optional_arguments_are_per_launch(self):
        code = (
            'extern "C" __global__ void read(float *x,float *y){y[0]=x ? x[0] : -1.f;}'
        )
        with use_compiler(), metalport.enable("mps"):
            k = cp.RawKernel(code, "read")
            x = cp.ones(1, dtype=cp.float32)
            y = cp.zeros_like(x)
            for buf, expected in [(None, -1), (x, 1), (None, -1)]:
                k((1,), (1,), (buf, y))
                self.assertEqual(y.get().item(), expected)
            with self.assertRaises(Unsupported):
                k((1,), (1,), (x, None))
