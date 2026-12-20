"""Regression checks for conditional SM89 helper translation."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

import torch
import metalport
from metalport import cupy_ops as cp
from metalport.compiler import ptx, sass, sass_calls, use_compiler
from metalport.compiler.sass_cfg import graph, verify
from metalport.runtime import Unsupported
from test_binary import cubin


class ControlFlow(unittest.TestCase):
    def test_selected_address_requires_consistent_base_and_condition(self):
        import struct
        from metalport.compiler.sass_cfg import lower

        words = [
            (0x0000000000007919, 0x2100),  # R0 = thread index
            (0x000000FF0000720C, 0x3F04070),  # P0 = R0 > 0
            (0x0000460000047AB9, 0xA00),  # descriptor
            (0x0000580000027A02, 0xF00),  # low half of arg0
            (0x00005A0002027A07, 0x4000000),  # choose arg0 or arg1
            (0x0000590000037A02, 0xF00),
            (0x00005B0003037A07, 0x4000000),
            (0x0000000400047825, 0x78E0202),
            (0x0000000004007986, 0xC101904),
            (0x094D, 0x3800000),
            (0x794D, 0x3800000),
            (0xFFFFFFF000007947, 0x383FFFF),
        ]

        def compile_words(items):
            code = b"".join(struct.pack("<QQ", *item) for item in items)
            return "\n".join(
                lower(
                    {352: (0, 8), 360: (1, 8)},
                    code,
                    [16 * (len(items) - 3), 16 * (len(items) - 2)],
                    8,
                    {},
                )
            )

        output = compile_words(words)
        self.assertEqual(output.count("st.global.u32"), 2)
        for bad in [(0x00005B0003037A07, 0), (0x0000590003037A07, 0x4000000)]:
            with self.subTest(bad=bad), self.assertRaises(Unsupported):
                compile_words(words[:6] + [bad] + words[7:])
        with self.assertRaisesRegex(Unsupported, "Unstable"):
            compile_words(words[:6] + [words[1]] + words[6:])

    def test_break_consumes_one_join(self):
        words = [
            (0x3000007945, 0x3800000),
            (0x942, 0x3800000),
            (0x1000000947, 0x3800000),
            (0x7941, 0x3800000),
            (0x794D, 0x3800000),
        ]
        edges, _ = graph(words)
        self.assertEqual(edges[2], (4, 3))
        for wrong in (0x1942, 0x10942, 0x7918):
            with self.subTest(wrong=wrong), self.assertRaises(Unsupported):
                graph([words[0], (wrong, 0x3800000), *words[2:]])

    def test_local_call_skips_only_an_unconditional_backedge(self):
        words = [
            (0x7918, 0),
            (0x7918, 0),
            (0x1000000944, 0x3C00000),
            (0xFFFFFFD000007947, 0x383FFFF),
            (0x7918, 0),
            (0x794D, 0x3800000),
        ]
        _, edges, jumps, _ = sass_calls.expand(words, {}, graph)
        self.assertEqual(edges[2], (4, 3))
        self.assertEqual(jumps[3], 1)
        for wrong in (0xFFFFFFD000000947, 0x1000007947):
            with self.subTest(wrong=wrong), self.assertRaises(Unsupported):
                sass_calls.expand(
                    words[:3] + [(wrong, 0x383FFFF)] + words[4:], {}, graph
                )

    def test_conditional_definition_requires_same_predicate(self):
        # if (!P0) R5 = ...; if (!P0) consume(R5)
        words = [
            (0x1000000947, 0x3800000),
            (0x7918, 0),
            (0x7918, 0),
            (0x1000000947, 0x3800000),
            (0x7918, 0),
            (0x794D, 0x3800000),
        ]

        def check(change=None):
            edges, _ = graph(words)
            reads = [{}, {}, {}, {}, {5: "word"}, {}]
            writes = [{}, {5: "word"}, change or {}, {}, {}, {}]
            return verify(edges, reads, writes, {}, {}, {}, {}, words=words)

        self.assertEqual(check(), {5})
        self.assertEqual(check({513: "predicate"}), {5})
        with self.assertRaises(Unsupported):
            check({512: "predicate"})
        for branch in (0x1000001947, 0x1000008947):
            words[3] = (branch, 0x3800000)
            with self.assertRaises(Unsupported):
                check()

    @unittest.skipUnless(importlib.util.find_spec("llvmlite"), "requires LLVM")
    def test_expanded_cache_does_not_bypass_ptx_budget(self):
        text = sass.translate(cubin(helper=3)).replace("<2048>", "<2049>")
        self.assertIn("<2049>", text)
        self.assertEqual(ptx._compile(text, True)[0], "put")
        with self.assertRaisesRegex(Unsupported, "register bank"):
            ptx.compile_module(text)

    @unittest.skipUnless(
        importlib.util.find_spec("llvmlite") and torch.backends.mps.is_available(),
        "requires MPS compiler",
    )
    def test_double_conversion_edges(self):
        import numpy as np

        rng = np.random.default_rng(8805)
        values = rng.integers(0, 2**64, size=65536, dtype=np.uint64).view(np.float64)
        edges = np.array(
            [
                0.0,
                2.0**-150,
                3 * 2.0**-150,
                2.0**-149,
                2.0**-126,
                1 + 2.0**-24,
                2.0**128 - 2.0**103,
                np.inf,
                np.nan,
            ]
        )
        edges = np.concatenate(
            [edges, np.nextafter(edges, 0.0), np.nextafter(edges, np.inf)]
        )
        values[: 2 * len(edges)] = np.concatenate([edges, -edges])
        lo, hi = values.view(np.int32).reshape(-1, 2).T.copy()
        with np.errstate(all="ignore"):
            expected = values.astype(np.float32)
        # Transport the doubles as register words. No MPS float64 tensor
        # or CPU fallback can implement the conversion for the shader.
        text = """.version 8.5
.target sm_89
.address_size 64
.visible .entry narrow(.param .u64 x, .param .u64 y, .param .u64 z)
{
.reg .b32 %r<6>;
.reg .b64 %d<10>;
.reg .f32 %f<2>;
.reg .f64 %fd<2>;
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
ld.global.u32 %r3, [%d3];
ld.global.u32 %r4, [%d4];
mov.b64 %fd0, {%r3, %r4};
cvt.rn.f32.f64 %f0, %fd0;
st.global.f32 [%d5], %f0;
ret;
}
"""
        with (
            tempfile.TemporaryDirectory() as tmp,
            use_compiler(),
            metalport.enable("mps") as state,
        ):
            path = Path(tmp) / "narrow.ptx"
            path.write_text(text)
            op = cp.RawModule(path=str(path)).get_function("narrow")
            x, y = (torch.from_numpy(w).to("mps") for w in (lo, hi))
            out = torch.zeros_like(x, dtype=torch.float32)
            op((256,), (256,), tuple(cp.asarray(v) for v in (x, y, out)))
            got = out.cpu().numpy()
            match = (got.view(np.uint32) == expected.view(np.uint32)) | (
                np.isnan(got) & np.isnan(expected)
            )
            self.assertEqual(int((~match).sum()), 0)
            self.assertEqual(state.counts["compiler/llvm_metal"], 1)
            promote = (
                text.split("ld.global.u32")[0].replace("narrow(", "promote(")
                + """ld.global.f32 %f0, [%d3];
cvt.f64.f32 %fd0, %f0;
{ .reg .b32 %temp; mov.b64 {%r3, %temp}, %fd0; }
{ .reg .b32 %temp; mov.b64 {%temp, %r4}, %fd0; }
st.global.u32 [%d4], %r3;
st.global.u32 [%d5], %r4;
ret;
}
"""
            )
            path = Path(tmp) / "promote.ptx"
            path.write_text(promote)
            op = cp.RawModule(path=str(path)).get_function("promote")
            xs = rng.integers(0, 2**32, size=65536, dtype=np.uint32)
            xs[:9] = [
                0,
                0x80000000,
                1,
                0x807FFFFF,
                0x800000,
                0x7F7FFFFF,
                0x7F800000,
                0xFF800000,
                0x7FC00000,
            ]
            vals = xs.view(np.float32)
            with np.errstate(all="ignore"):
                expected = vals.astype(np.float64)
            out.copy_(torch.from_numpy(vals))
            op((256,), (256,), tuple(cp.asarray(v) for v in (out, x, y)))
            got = (
                torch.stack([x.cpu(), y.cpu()], dim=1).numpy().view(np.float64).ravel()
            )
            match = (got.view(np.uint64) == expected.view(np.uint64)) | (
                np.isnan(got) & np.isnan(expected)
            )
            self.assertEqual(int((~match).sum()), 0)
            self.assertEqual(state.counts["compiler/llvm_metal"], 2)
