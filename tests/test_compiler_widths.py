"""Multi-width LLVM, extension project and CuPy source tests."""

from importlib.util import find_spec
from pathlib import Path
import shutil
import tempfile
import unittest

import torch
import metalport
from metalport.compiler import use_compiler, cuda, from_llvm
from metalport.compiler.extension import resolve
from metalport.compiler.headers import expand
from metalport.runtime import Unsupported
from validation.round122.host import HOST, CPP, DEVICE


class Headers(unittest.TestCase):
    def test_nested_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ops").mkdir()
            (root / "ops/x.h").write_text('#pragma once\n#include "detail/y.cuh"')
            (root / "ops/detail").mkdir()
            (root / "ops/detail/y.cuh").write_text("body")
            (root / "link").symlink_to(root / "ops", target_is_directory=True)
            self.assertEqual(
                expand(root / "a.cu", '#include "ops/x.h"\n#include "ops/x.h"'), "body"
            )
            for name in ("link/x.h", "ops/../ops/x.h", "ops//x.h", "ops/./x.h"):
                with self.assertRaises(Unsupported):
                    expand(root / "a.cu", f'#include "{name}"')


@unittest.skipUnless(
    torch.backends.mps.is_available()
    and shutil.which("clang++")
    and find_spec("llvmlite"),
    "Needs MPS compiler",
)
class CompilerWidths(unittest.TestCase):
    @torch.inference_mode()
    def test_bit_builtins(self):
        vals = [0, 1, -1, -2, 2**31, 2**32, -(2**63), 2**63 - 1, -(2**48) + 3]
        vals += [1 << i for i in range(63)]
        x = torch.tensor(vals, dtype=torch.int64, device="mps")
        src = """extern "C" __global__ void f(long long *x, long long *y){
        int i=threadIdx.x; y[i]=OP(x[i]);}"""
        unsigned = [int(v) % (1 << 64) for v in vals]
        for op, fn in [
            ("__popcll", int.bit_count),
            ("__clzll", lambda v: 64 - v.bit_length()),
            ("__ffsll", lambda v: (v & -v).bit_length()),
            ("__brevll", lambda v: int(f"{v:064b}"[::-1], 2)),
        ]:
            y = torch.empty_like(x)
            cuda(src.replace("OP", op), "f").launch(
                (1,), (len(vals),), (x, y), full=True
            )
            self.assertEqual(
                [v % (1 << 64) for v in y.tolist()], list(map(fn, unsigned)), op
            )

    @torch.inference_mode()
    def test_extension_metadata(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            (base / "include").mkdir()
            (base / "include/op.cuh").write_text(DEVICE)
            src = expand(
                base / "model.cu",
                '#include "include/op.cuh"\n'
                + HOST.replace("x.numel()", "x.size(x.dim()-3)*x.stride(0)"),
            )
            x = torch.arange(231, dtype=torch.float32, device="mps").view(3, 7, 11)
            op = resolve(CPP, src, ["apply"], {}).apply
            torch.testing.assert_close(op(x), x * x - 0.125)
            with self.assertRaises(Unsupported):
                resolve(
                    CPP, src.replace("stride(0)", "stride(3)"), ["apply"], {}
                ).apply(x)

    def test_cupy_warmup(self):
        from metalport import cupy_ops as cp

        with use_compiler(), metalport.enable("mps") as state:
            src = """template<int N> __global__ void plus(float *x,float *y){
            int i=threadIdx.x;y[i]=x[i]+N;
            }"""
            names = ("plus<3>", "plus<5>")
            mod = cp.RawModule(code=src, name_expressions=names)
            with self.assertRaises(Unsupported):
                mod.compile(log_stream=True)
            self.assertIsNone(mod.compile())
            self.assertEqual(state.counts["cupy/compile_llvm_metal"], 2)
            for name, n in zip(names, (3, 5)):
                x = torch.arange(32, device="mps", dtype=torch.float32)
                y = torch.zeros_like(x)
                mod.get_function(name)((1,), (32,), (cp.asarray(x), cp.asarray(y)))
                torch.testing.assert_close(y, x + n)

    @torch.inference_mode()
    def test_triton_widths(self):
        # Scalar LLVM projections of the fresh Triton exports. Every lane
        # uses its own index. A width mismatch must fail before dispatch.
        for width, reg, dtype in (
            (16, "c", torch.float16),
            (32, "r", torch.int32),
            (64, "l", torch.int64),
        ):
            ir = rf'''define ptx_kernel void @copy(ptr addrspace(1) %x, ptr addrspace(1) %y,
                ptr addrspace(1) %s,ptr addrspace(1) %t){{
                %idx=call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
                %a=getelementptr i{width}, ptr addrspace(1) %x,i32 %idx
                %b=getelementptr i{width}, ptr addrspace(1) %y,i32 %idx
                %v=call i{width} asm sideeffect "mov.u{width} $0, 0x0;\0A\09ld.global.b{width} {{ $0 }}, [ $1 + 0 ];", "={reg},l"(ptr addrspace(1) %a)
                call void asm sideeffect "st.global.b{width} [ $1 + 0 ], {{ $0 }};", "{reg},l"(i{width} %v,ptr addrspace(1) %b)
                ret void
            }}
            declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()'''
            op = from_llvm(ir, "copy", triton_warps=1)
            x = torch.arange(32, dtype=dtype, device="mps")
            y = torch.empty_like(x)
            op.launch((1,), (32,), (x, y), full=True)
            self.assertTrue(torch.equal(x, y))
            with self.assertRaises(Unsupported):
                from_llvm(
                    ir.replace("st.global.b", "st.global.b8"), "copy", triton_warps=1
                )
