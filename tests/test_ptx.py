"""Textual PTX control flow, storage and ABI checks."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import torch

import metalport
from metalport import cupy_ops as cp
from metalport.compiler import use_compiler
from metalport.compiler.ptx import compile_module
from metalport.runtime import Unsupported

VECTOR = """
.version 8.5
.target sm_89
.address_size 64
.visible .entry scale(
.param .u64 src,
.param .u64 dst,
.param .u32 count,
.param .f32 alpha
)
{
.reg .pred %p<2>;
.reg .b32 %r<6>;
.reg .b64 %rd<8>;
.reg .f32 %f<5>;
ld.param.u64 %rd1, [src];
ld.param.u64 %rd2, [dst];
ld.param.u32 %r1, [count];
ld.param.f32 %f1, [alpha];
mov.u32 %r2, %tid.x;
mov.u32 %r3, %ntid.x;
mov.u32 %r4, %ctaid.x;
mad.lo.s32 %r5, %r3, %r4, %r2;
setp.ge.u32 %p1, %r5, %r1;
@%p1 bra done;
cvta.to.global.u64 %rd3, %rd1;
cvta.to.global.u64 %rd4, %rd2;
mul.wide.u32 %rd5, %r5, 4;
add.s64 %rd6, %rd3, %rd5;
add.s64 %rd7, %rd4, %rd5;
ld.global.f32 %f2, [%rd6];
mul.f32 %f3, %f1, %f2;
st.global.f32 [%rd7], %f3;
done:
ret;
}
"""
READY = importlib.util.find_spec("llvmlite")


@unittest.skipUnless(READY, "needs the optional compiler")
class PTX(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "scale.ptx"
        self.file.write_text(VECTOR)

    def test_compiler_required(self):
        with self.assertRaises(Unsupported):
            cp.RawModule(path=str(self.file))

    def test_abi(self):
        name, plan, sizes = compile_module(VECTOR)
        self.assertEqual(name, "scale")
        self.assertEqual(sizes, ())
        self.assertEqual(
            plan.parameters,
            (
                ("read", "float"),
                ("write", "float"),
                ("scalar", "i32"),
                ("scalar", "float"),
            ),
        )

    def test_file_guards(self):
        with use_compiler():
            for options in (
                dict(code="invalid"),
                dict(options=("-O2",)),
                dict(name_expressions=("scale",)),
            ):
                with self.assertRaises(Unsupported):
                    cp.RawModule(path=str(self.file), **options)
            link = self.file.parent / "alias.ptx"
            link.symlink_to(self.file)
            for p in [
                link,
                self.file.with_suffix(".cubin"),
                self.file.with_suffix(".fatbin"),
            ]:
                with self.assertRaises(Unsupported):
                    cp.RawModule(path=str(p))
            for data in (
                b"\x7fELF\x00\xff",
                b"",
                b" " * 131073,
                VECTOR.encode() + b"\x00",
                VECTOR.encode() * 2,
            ):
                self.file.write_bytes(data)
                with self.assertRaises(Unsupported):
                    cp.RawModule(path=str(self.file))

    def test_verifier(self):
        for before, after in [
            ("@%p1 bra done;", "@%p1 bra missing;"),
            ("done:", "done:\ndone:"),
            ("%r<6>", "%r<5>"),
            ("%rd3, %rd5;", "%rd3, %rd4;"),
            ("%rd3, %rd5;", "%rd3, %rd0;"),
            ("mul.f32", "other.f32"),
            ("mul.f32", "@%p1 mul.f32"),
            ("ld.global.f32", "ld.shared.f32"),
            ("st.global.f32", "st.global.u64"),
            ("[%rd6]", "[0]"),
            ("cvta.to.global.u64 %rd3, %rd1;", "mov.u64 %rd3, 7;"),
            ("ld.param.u32 %r1, [count];", "ld.param.u32 %r1, [dst];"),
            ("mov.u32 %r2, %tid.x;", "mov.u32 %r2, %clock;"),
            (
                "ld.global.f32 %f2, [%rd6];",
                "@%p1 bra skip;\nld.global.f32 %f2, [%rd6];\nskip:",
            ),
            ("address_size 64", "address_size 32"),
        ]:
            with self.subTest(after=after), self.assertRaises(Unsupported):
                compile_module(VECTOR.replace(before, after))

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    @torch.inference_mode()
    def test_launch_and_guards(self):
        with use_compiler(), metalport.enable("mps") as state:
            mod = cp.RawModule(path=str(self.file))
            mod.compile()
            with self.assertRaises(Unsupported):
                mod.get_function("entry")
            kernel = mod.get_function("scale")
            self.file.unlink()
            src = torch.arange(99, dtype=torch.float32, device="mps")
            dst = torch.full_like(src, -1)

            def launch(x, y, n):
                kernel(
                    (4,),
                    (32,),
                    (cp.asarray(x) if x is not None else None, cp.asarray(y), n, 1.5),
                )

            launch(src[1:-1], dst[1:-1], 97)
            self.assertTrue(torch.equal(dst[1:-1], src[1:-1] * 1.5))
            self.assertEqual(state.counts["compiler/llvm_metal"], 1)
            self.assertEqual(state.counts["cupy/ptx"], 1)
            for x, y, n in (
                (src, dst[:-1], 99),
                (src[:-1], dst, 99),
                (None, dst, 99),
                (src, src, 99),
            ):
                dst.fill_(-1)
                with self.assertRaises(Unsupported):
                    launch(x, y, n)
                self.assertTrue((dst == -1).all())
                self.assertTrue(torch.equal(src.cpu(), torch.arange(99).float()))

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    @torch.inference_mode()
    def test_record(self):
        text = VECTOR.replace(".u32 count", ".align 4 .b8 count[12]").replace(
            "[count]", "[count+8]"
        )
        with self.assertRaises(Unsupported):
            compile_module(text.replace("count+8", "count+12"))
        self.file.write_text(text)
        with use_compiler(), metalport.enable("mps"):
            fn = cp.RawModule(path=str(self.file)).get_function("scale")
            x = torch.arange(19, dtype=torch.float32, device="mps")
            y = torch.zeros_like(x)
            for n in (2, 4, 3):
                record = torch.full((n,), 19, dtype=torch.int32, device="mps")

                def run():
                    fn(
                        (1,),
                        (32,),
                        (cp.asarray(x), cp.asarray(y), cp.asarray(record), 0.5),
                    )

                if n != 3:
                    with self.assertRaises(Unsupported):
                        run()
                    self.assertTrue((y == 0).all())
                else:
                    run()
                    self.assertTrue(torch.equal(y, x * 0.5))

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    @torch.inference_mode()
    def test_resident_record(self):
        from metalport.placement import resident_owner

        self.file.write_text(VECTOR.replace(".u32 count", ".align 4 .b8 count[12]"))
        with use_compiler(), metalport.enable("mps"):
            fn = cp.RawModule(path=str(self.file)).get_function("scale")
            x = torch.arange(19, dtype=torch.float32, device="mps")
            y = torch.zeros_like(x)
            for n in (1, 4, 3):
                record = torch.full((n,), 19, dtype=torch.int32, device="mps")
                args = (
                    cp.asarray(x),
                    resident_owner(y),
                    resident_owner(record),
                    cp.float32(0.5),
                )
                if n != 3:
                    with self.assertRaises(Unsupported):
                        fn((1,), (32,), args)
                    self.assertTrue((y == 0).all())
                else:
                    fn((1,), (32,), args)
                    self.assertTrue(torch.equal(y, x * 0.5))
