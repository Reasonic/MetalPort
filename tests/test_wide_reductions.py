"""Global and threadgroup 64-bit reductions and PTX side effects."""

import importlib.util
import shutil
import unittest

import torch

import metalport
from benchmarks.field.counters import PTX as TICKETS
from benchmarks.field.wide_reductions import (
    CASTS,
    OPS,
    SOURCE,
    check,
    extension,
    ptx,
)
from metalport.compiler import cuda, use_compiler
from metalport.compiler.ptx import compile_module
from metalport.runtime import Unsupported

llvm = importlib.util.find_spec("llvmlite") is not None
clang = llvm and shutil.which("clang++")


@unittest.skipUnless(llvm, "LLVM")
class Validation(unittest.TestCase):
    def test_invalid_ptx(self):
        source = ptx("and", False)
        for bad in (
            source.replace("red.global.and", "red.global.exch"),
            source.replace("[%rd7], %rd9", "[%rd10], %rd9"),
            source.replace("[%rd7], %rd9", "[%rd7], %rd11"),
            source.replace("[%rd7], %rd9", "[%rd7], %r1"),
            source.replace("[%rd7], %rd9", "[%rd7]"),
            source.replace("red.global.", "red.shared."),
            source.replace("and.b64", "and.b16"),
            source.replace("ret;", "ld.global.nc.u32 %r2, [%rd7];\nret;"),
        ):
            with self.subTest(bad=bad), self.assertRaises(Unsupported):
                compile_module(bad)

    def test_observed_word(self):
        for op in OPS:
            source = (
                ptx(op, True)
                .replace("ld.global.u64 %rd9, [%rd8];", "mov.u64 %rd9, 7;")
                .replace("ret;", "st.global.u64 [%rd8], %rd10;\nret;")
            )
            with self.subTest(op=op):
                self.assertTrue(compile_module(source)[1].ordered_grid)
                self.assertFalse(compile_module(ptx(op, False))[1].ordered_grid)

    @unittest.skipUnless(clang, "Clang")
    def test_reject_non_reductions(self):
        for bad in (
            "out[i+1]=atomicOr(out,src[i]);",
            "atomicAnd(out,src[i]); atomicOr(out,src[i]);",
            "atomicAnd(out,src[i]); out[i+1]=out[0];",
        ):
            with self.subTest(bad=bad), self.assertRaises(Unsupported):
                cuda(SOURCE.replace("atomicOP(out+i%count, src[i]);", bad), "reduce64")

    @unittest.skipUnless(clang, "Clang")
    def test_wrong_pointer_width(self):
        for cast in ("(unsigned int*)", "(float*)", "reinterpret_cast<unsigned int*>"):
            with self.assertRaises(Unsupported):
                extension("or", cast)


@unittest.skipUnless(llvm and torch.backends.mps.is_available(), "MPS + LLVM")
class Device(unittest.TestCase):
    @torch.inference_mode()
    def test_returned_ptx_words(self):
        for op in (*OPS, "min", "max", "exch"):
            src = (
                ptx(op, True)
                .replace("min.b64", "min.u64")
                .replace("max.b64", "max.u64")
                .replace("ld.global.u64 %rd9, [%rd8];", "mov.u64 %rd9, 4294967303;")
                .replace("ret;", "st.global.u64 [%rd8], %rd10;\nret;")
            )
            with self.subTest(op=op):
                self.check_returned(compile_module(src)[1], op)

    def check_returned(self, kernel, op):
        update = dict(OPS, min=min, max=max, exch=lambda a, b: b)[op]
        start = [-1, -(1 << 63), 0, 2**32 - 4, 2**51]
        want = start.copy()
        tickets = []
        for i in range(192):
            j = i % len(want)
            tickets.append(want[j])
            val = update(want[j] % 2**64, 2**32 + 7)
            want[j] = (val + 2**63) % 2**64 - 2**63
        cells = torch.tensor(start, device="mps", dtype=torch.int64)
        old = torch.zeros(192, device="mps", dtype=torch.int64)
        self.assertTrue(kernel.ordered_grid)
        kernel.launch((3,), (64,), (cells, old, len(start)))
        self.assertEqual(cells.tolist(), want)
        self.assertEqual(old.tolist(), tickets)
        # A late invalid store must discard every earlier update.
        before = cells.clone()
        old.fill_(73)
        with self.assertRaises(Unsupported):
            kernel.launch((3,), (64,), (cells, old[:-1], len(start)))
        self.assertTrue(torch.equal(cells, before))
        self.assertTrue(torch.all(old == 73))
        with self.assertRaisesRegex(Unsupported, "65536"):
            kernel.launch((1025,), (64,), (cells, old, len(start)))

    @unittest.skipUnless(clang, "Clang")
    @torch.inference_mode()
    def test_returned_cuda_words(self):
        for op in (*OPS, "min", "max", "exch"):
            src = SOURCE.replace(
                "const unsigned long long* src", "unsigned long long* src"
            )
            src = src.replace(
                "atomicOP(out+i%count, src[i]);",
                f"src[i]=atomic{op.title()}(out+i%count,4294967303ULL);",
            )
            with self.subTest(op=op):
                self.check_returned(cuda(src, "reduce64"), op)

    @unittest.skipUnless(clang, "Clang")
    @torch.inference_mode()
    def test_full_width_extrema(self):
        # More than the ordered launch limit, with sign and high-word changes.
        rng = torch.Generator().manual_seed(159710)
        values = torch.randint(
            -(2**63), 2**63 - 1, (131072,), generator=rng, dtype=torch.int64
        )
        src = values.to("mps")
        for op, fn, start in (("min", min, -1), ("max", max, 0)):
            gold = []
            for j in range(7):
                x = fn(v % 2**64 for v in values[j::7].tolist())
                gold.append((x + 2**63) % 2**64 - 2**63)
            code = ptx(op, False).replace(op + ".b64", op + ".u64")
            for kernel in (
                cuda(SOURCE.replace("OP", op.title()), "reduce64"),
                compile_module(code)[1],
            ):
                self.assertFalse(kernel.ordered_grid)
                out = torch.full((7,), start, device="mps", dtype=torch.int64)
                kernel.launch((512,), (256,), (out, src, 7))
                self.assertEqual(out.tolist(), gold)

    @torch.inference_mode()
    def test_word_reductions(self):
        for op, result in (
            ("min.s32", -2),
            ("max.s32", 7),
            ("min.u32", 7),
            ("max.u32", -2),
            ("add.s32", 5),
            ("add.u32", 5),
            ("and.b32", 6),
            ("or.b32", -1),
            ("xor.b32", -7),
        ):
            text = TICKETS.replace("atom.global.OP.u32 %r8,", "red.global." + op)
            text = text.replace(
                "st.global.u32 [%rd8], %r8;", "st.global.u32 [%rd8], %r1;"
            )
            plan = compile_module(text)[1]
            x = torch.full((32,), -2, dtype=torch.int32, device="mps")
            y = torch.zeros_like(x)
            plan.launch((1,), (32,), (x, y, 7, 32))
            self.assertEqual(y.tolist(), [7] * 32)
            self.assertEqual(x.tolist(), [result] * 32)

    @unittest.skipUnless(clang, "Clang")
    @torch.inference_mode()
    def test_wide_inputs(self):
        with use_compiler(), metalport.enable("mps"):
            for op in OPS:
                counts = check(op, 8, 95103)
                self.assertEqual(counts["rollback"], 40)
                self.assertEqual(counts["wrapper1"], 8)
            for cast in CASTS:
                fn = extension("or", cast)
                for dtype in (torch.float32, torch.int32):
                    with self.assertRaises(Unsupported):
                        fn(torch.zeros(32, device="mps", dtype=dtype))
