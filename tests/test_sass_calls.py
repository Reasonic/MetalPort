"""Direct device calls with real binary parsing and no external files."""

import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest

import torch

import metalport
from metalport import cupy_ops as cp
from metalport.compiler import ptx, sass, use_compiler
from metalport.runtime import Unsupported
from test_binary import cubin


def replace_word(data, pc, word=None, flags=None):
    text = sass._SECTION.unpack_from(
        data, sass._ELF.unpack_from(data)[6] + 11 * sass._SECTION.size
    )
    offset = text[4] + 16 * pc
    old, bits = struct.unpack_from("<QQ", data, offset)
    new = struct.pack(
        "<QQ", old if word is None else word, bits if flags is None else flags
    )
    return data[:offset] + new + data[offset + 16 :]


class Calls(unittest.TestCase):
    def test_two_continuations_and_mutable_body(self):
        for immediate in (3, 19, 0xFFFFFFFF):
            code = sass.translate(cubin(helper=immediate))
            self.assertEqual(code.count("trap;"), 2)
            self.assertIn("%r0, 224;", code)
            self.assertIn("%r0, 256;", code)
            self.assertEqual(code.count(f"%r5, {immediate};"), 2)
            if importlib.util.find_spec("llvmlite"):
                self.assertEqual(ptx.compile_module(code)[0], "put")

    def test_reject_bad_function_boundaries(self):
        data = cubin(helper=7)
        for pc, word, flags in (
            (13, 0x4100007944, None),  # unaligned
            (13, 0x5000007944, None),  # middle of helper
            (13, 0x4000000944, None),  # predicated entry
            (13, None, 0x3800000),  # wrong call mode
            (18, 0x7944, 0x3C00000),  # recursion / nested call
            (18, 0x794D, 0x3800000),  # entry exit in callee
            (18, 0x1000007947, 0x3800000),  # branch beyond RET
            (18, None, 1 << 62),  # unknown control bits
            (19, 0xFFFFFED000007950, None),  # incorrect return base
            (19, 0xFFFFFEC001007950, None),  # odd return pair
            (19, 0xFFFFFEC008007950, None),  # register out of range
            (19, None, 0x383FFFF),
            (20, 0x7918, 0),
            (21, 0x7802, 0xF00),
        ):
            with (
                self.subTest(pc=pc, word=word, flags=flags),
                self.assertRaises(Unsupported),
            ):
                sass.translate(replace_word(data, pc, word, flags))

    def test_reject_undefined_or_clobbered_values(self):
        data = cubin(helper=13)
        for pc, word, flags in (
            (11, 0x67802, 0xF00),  # no high return word
            (18, 0x607057810, 0x7FFE0FF),  # R7 undefined
            (18, 0x37802, 0xF00),  # corrupt the upper pointer half
            (18, 0x27802, 0xF00),  # corrupt the lower pointer half
            (18, 0x05057810, 0x7F1E0FF | 1 << 36),
        ):
            with self.subTest(pc=pc, word=word), self.assertRaises(Unsupported):
                sass.translate(replace_word(data, pc, word, flags))

    def test_predicated_local_branch(self):
        # A branch may skip the first assignment. Reading its destination
        # after the join must still require a definition on both paths.
        from metalport.compiler.sass_cfg import graph, verify

        edges, _ = graph(
            [
                (0x7802, 0xF00),
                (0x1000000947, 0x3800000),
                (0x7802, 0xF00),
                (0x794D, 0x3800000),
            ]
        )
        args = ([{}, {}, {}, {5: "word"}], [{}, {}, {5: "word"}, {}], {}, {}, {}, {})
        with self.assertRaisesRegex(Unsupported, "at join"):
            verify(edges, *args)
        args[1][0][5] = "word"
        verify(edges, *args)

    @unittest.skipUnless(
        importlib.util.find_spec("llvmlite") and torch.backends.mps.is_available(),
        "requires MPS compiler",
    )
    def test_body_changes_result_and_bad_return_rolls_back(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            use_compiler(),
            metalport.enable("mps") as state,
        ):
            for j, n in enumerate((3, 19, 0xFFFFFFFF)):
                data = cubin(helper=n)
                path = Path(tmp) / f"body-{j}.cubin"
                path.write_bytes(data)
                op = cp.RawModule(path=str(path)).get_function("put")
                out = torch.full((41,), -1, dtype=torch.int32, device="mps")
                op((2,), (32,), (cp.asarray(out), 37))
                self.assertEqual(
                    out.cpu().tolist(),
                    [42 + 2 * (n if n < 2**31 else -1)] * 37 + [-1] * 4,
                )
            for pc, word in ((14, 0xE000007802), (11, 0x100017802)):
                path = Path(tmp) / f"bad-{pc}.cubin"
                path.write_bytes(replace_word(data, pc, word))
                op = cp.RawModule(path=str(path)).get_function("put")
                out.fill_(-7)
                with self.assertRaisesRegex(Unsupported, "device assertion"):
                    op((2,), (32,), (cp.asarray(out), 37))
                self.assertEqual(out.cpu().tolist(), [-7] * 41)
            self.assertEqual(state.counts["cupy/sass"], 5)

    @unittest.skipUnless(
        importlib.util.find_spec("llvmlite") and torch.backends.mps.is_available(),
        "requires MPS compiler",
    )
    def test_rounded_product_does_not_flush_inputs_or_outputs(self):
        import numpy as np

        # Include signed zeros, ties on either side of the smallest normal,
        # and tiny times huge products which return to the normal range.
        edges = [
            0,
            1,
            2,
            3,
            0x7FFFFF,
            0x800000,
            0x800001,
            0x3F000000,
            0x3F800000,
            0x7E800000,
            0x7F000000,
            0x7F7FFFFF,
            0x7F800000,
            0x7F800001,
        ]
        edges += [n | 0x80000000 for n in edges]
        words = np.random.default_rng(721).integers(
            0, 2**32, size=(2, 2**20), dtype=np.uint32
        )
        words[0, : len(edges) ** 2] = np.repeat(edges, len(edges))
        words[1, : len(edges) ** 2] = np.tile(edges, len(edges))
        x, y = words.view(np.float32)
        with np.errstate(all="ignore"):
            reference = x * y
        text = """.version 8.5
.target sm_89
.address_size 64
.visible .entry product(.param .u64 x, .param .u64 y, .param .u64 z)
{
.reg .b32 %r<3>;
.reg .b64 %d<10>;
.reg .f32 %f<3>;
mov.u32 %r0, %tid.x;
mov.u32 %r1, %ctaid.x;
mad.lo.u32 %r2, %r1, 256, %r0;
mul.wide.u32 %d6, %r2, 4;
ld.param.u64 %d0, [x];
ld.param.u64 %d1, [y];
ld.param.u64 %d2, [z];
cvta.to.global.u64 %d7, %d0;
add.s64 %d3, %d7, %d6;
cvta.to.global.u64 %d8, %d1;
add.s64 %d4, %d8, %d6;
cvta.to.global.u64 %d9, %d2;
add.s64 %d5, %d9, %d6;
ld.global.f32 %f0, [%d3];
ld.global.f32 %f1, [%d4];
mul.rn.f32 %f2, %f0, %f1;
st.global.f32 [%d5], %f2;
ret;
}
"""
        with (
            tempfile.TemporaryDirectory() as tmp,
            use_compiler(),
            metalport.enable("mps") as state,
        ):
            path = Path(tmp) / "product.ptx"
            path.write_text(text)
            op = cp.RawModule(path=str(path)).get_function("product")
            xs = [torch.from_numpy(v).to("mps") for v in (x, y)]
            out = torch.zeros_like(xs[0])
            op((4096,), (256,), tuple(cp.asarray(v) for v in [*xs, out]))
            got = out.cpu().numpy()
            match = (got.view(np.uint32) == reference.view(np.uint32)) | (
                np.isnan(got) & np.isnan(reference)
            )
            self.assertEqual(int((~match).sum()), 0)
            self.assertEqual(state.counts["compiler/llvm_metal"], 1)
