"""Proof obligations for SM89 device memory, compare exchange and conversion."""

import importlib.util
import unittest

import numpy as np
import torch

from metalport.compiler import ptx
from metalport.compiler.sass_calls import schedule_addresses
from metalport.compiler.sass_reduction import cas_read
from metalport.compiler.sass_tables import indirect_reads
from metalport.runtime import Unsupported


class Recovery(unittest.TestCase):
    def test_table_requires_an_untouched_aligned_load_pair(self):
        words = [
            (0x0402027981, 0xC1E1B00),
            (0x0204067211, 0x78010FF),
            (0x0905057210, 0x7FFE0FF),
            (0x0304077211, 0xF1405),
            (0x0406077981, 0xC1E1900),
        ]
        writes = [{2, 3}, {6, 512}, {5}, {7}, {7}]
        edges = {j: (j + 1,) for j in range(len(words))}

        def verify(seq=words, defs=writes, labels=()):
            return indirect_reads(seq, edges, labels, defs)

        self.assertEqual(verify(), {0: {4}})
        for label in range(1, 5):
            self.assertEqual(verify(labels=[label]), {})
        for r in [3, 4, 6, 512]:
            bad = writes.copy()
            bad[2] = {r}
            self.assertEqual(verify(defs=bad), {})
        for j, low, high in [
            (0, 0, 0x200),
            (1, 0, 0x800),
            (3, 0, 0x800),
            (3, 0, 1 << 23),
            (3, 1 << 32, 0),
            (3, 0, 1),
        ]:
            altered = words.copy()
            a, b = altered[j]
            altered[j] = a ^ low, b ^ high
            self.assertEqual(verify(altered), {})

    def test_cas_guess_requires_same_cell_with_no_intervening_writer(self):
        words = [
            (0x10000004067984, 0x800),
            (0x0706077221, 0),
            (0x1000060407738D, 0x1800007),
        ]
        edges = {0: (1,), 1: (2,)}

        def read(at=words[0], middle=words[1], dst=7, labels=()):
            return cas_read([at, middle, words[2]], edges, labels, [{6}, {dst}, {7}], 2)

        self.assertEqual(read(), 0)
        for r in (4, 6):
            self.assertIsNone(read(dst=r))
        for mask in (1 << 40, 1 << 24, 1 << 16, 1 << 12):
            self.assertIsNone(read(at=(words[0][0] ^ mask, 0x800)))
        self.assertIsNone(read(labels=[1]))
        self.assertIsNone(read(labels=[2]))
        self.assertIsNone(read(middle=(0x7B1D, 0x10000)))

    def test_high_address_motion_checks_gate_carry_and_both_sources(self):
        high = (0x65000F0F7A11, 0x20F1414)
        other = (0x5A0009102A11, 0x78610FF)

        def schedule(first=other, second=high):
            return schedule_addresses([first, second], {0: (1,), 1: (2,)}, set(), {})

        self.assertEqual(schedule(), [high, other])
        for r in (15, 20):
            a = other[0] & ~(255 << 16) | r << 16
            self.assertEqual(schedule((a, other[1]))[-1], high)
        self.assertEqual(schedule((other[0], 0x78810FF))[-1], high)
        self.assertEqual(schedule((other[0] ^ 6 << 24, other[1]))[-1], high)
        self.assertEqual(schedule(second=(high[0] ^ 0x1000, high[1]))[0], other)


CAS = """.version 8.5
.target sm_89
.address_size 64
.visible .entry elect(.param .u64 out)
{
.reg .b32 %r<8>;
.reg .b64 %d<6>;
.reg .pred %p<2>;
.shared .align 4 .b8 cell[4];
mov.u64 %d0, cell;
mov.u32 %r0, %tid.x;
setp.ne.u32 %p0, %r0, 0;
@%p0 bra join;
st.shared.u32 [%d0], 2147483648;
join:
bar.sync 0;
add.u32 %r1, %r0, 1;
atom.shared.cas.b32 %r2, [%d0], 2147483648, %r1;
mov.u32 %r3, %ctaid.x;
mad.lo.u32 %r4, %r3, 64, %r0;
mul.wide.u32 %d1, %r4, 4;
ld.param.u64 %d2, [out];
cvta.to.global.u64 %d3, %d2;
add.s64 %d4, %d3, %d1;
st.global.u32 [%d4], %r2;
ret;
}
"""

UNARY = """.version 8.5
.target sm_89
.address_size 64
.visible .entry unary(.param .u64 src,.param .u64 dst)
{
.reg .b32 %r<6>;
.reg .b64 %d<10>;
.reg .f32 %f<2>;
.reg .f64 %fd<2>;
mov.u32 %r0, %tid.x;
mov.u32 %r1, %ctaid.x;
mad.lo.u32 %r2, %r1, 256, %r0;
mul.wide.u32 %d0, %r2, 4;
ld.param.u64 %d1, [src];
ld.param.u64 %d2, [dst];
cvta.to.global.u64 %d3, %d1;
cvta.to.global.u64 %d4, %d2;
add.s64 %d5, %d4, %d0;
add.s64 %d6, %d3, %d0;
ld.global.f32 %f0, [%d6];
ex2.approx.ftz.f32 %f1, %f0;
st.global.f32 [%d5], %f1;
ret;
}
"""


@unittest.skipUnless(
    importlib.util.find_spec("llvmlite") and torch.backends.mps.is_available(),
    "requires MPS compiler",
)
class Numerical(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.inference_mode())

    def test_contended_cas_returns_original_bits(self):
        _, kernel, _ = ptx.compile_module(CAS)
        out = torch.zeros((128, 64), device="mps", dtype=torch.int32)
        kernel.launch((128,), (64,), [out])
        old = out.cpu()
        won = old == -(1 << 31)
        self.assertTrue((won.sum(1) == 1).all())
        winner = won.int().argmax(1, keepdim=True) + 1
        self.assertTrue((won | (old == winner)).all())

    def test_cas_does_not_bypass_shared_hazards(self):
        _, kernel, _ = ptx.compile_module(CAS.replace("bar.sync 0;", ""))
        out = torch.full((64,), -17, device="mps", dtype=torch.int32)
        with self.assertRaisesRegex(Unsupported, "shared-memory hazard"):
            kernel.launch((1,), (64,), [out])
        self.assertTrue((out.cpu() == -17).all())

    def test_cas_rejects_external_address(self):
        with self.assertRaises(Unsupported):
            ptx.compile_module(
                CAS.replace("mov.u64 %d0, cell;", "ld.param.u64 %d0, [out];")
            )

    def test_ftz_range_and_rounding(self):
        rng = np.random.default_rng(9821469)
        x = rng.uniform(-130, 129, 2**18).astype(np.float32)
        x[6:12] = [-np.inf, np.inf, -126, 128, np.nan, -0.0]
        x[:6] = np.nextafter(x[6:12], np.float32(-np.inf))
        with np.errstate(over="ignore", invalid="ignore"):
            expected = np.exp2(x.astype(np.float64)).astype(np.float32)
            expected[expected < np.finfo(np.float32).tiny] = 0
        actual = self.unary(UNARY, x)
        self.assertTrue(np.array_equal(np.isnan(actual), np.isnan(expected)))
        valid = ~np.isnan(expected)
        delta = np.abs(
            actual[valid].view(np.int32).astype(np.int64)
            - expected[valid].view(np.int32)
        )
        self.assertLessEqual(delta.max(), 1)
        self.assertLessEqual(np.count_nonzero(delta), 10)
        np.testing.assert_array_equal(actual[:12], expected[:12])

    def test_field_error_with_infinite_outputs(self):
        from benchmarks.field.numerical import check_launch

        _, kernel, _ = ptx.compile_module(UNARY)

        def compare(x, expected):
            src = torch.tensor([x, 0.0])
            return check_launch(
                kernel,
                None,
                [src, torch.zeros_like(src)],
                {1: torch.tensor([expected, 1.0 + 2.0**-20])},
                (1,),
                (2,),
            )

        self.assertEqual(compare(float("inf"), float("inf")), 2.0**-20)
        for x, ref in [(float("inf"), -float("inf")), (float("nan"), float("nan"))]:
            with self.assertRaises(AssertionError):
                compare(x, ref)

    def test_signed_wide_scaling_before_narrowing(self):
        code = UNARY.replace(
            "add.s64 %d6, %d3, %d0;",
            "mul.wide.u32 %d7, %r2, 8;\nadd.s64 %d6, %d3, %d7;",
        )
        code = code.replace(
            "ld.global.f32 %f0, [%d6];\nex2.approx.ftz.f32 %f1, %f0;",
            """ld.global.u64 %d8, [%d6];
cvt.rn.f64.s64 %fd0, %d8;
mul.f64 %fd1, %fd0, 0d3C0921FB54442D18;
cvt.rn.f32.f64 %f1, %fd1;""",
        )
        x = np.random.default_rng(916).integers(-(2**63), 2**63, 2**16, dtype=np.int64)
        x[:7] = [-(2**63), 2**63 - 1, 0, -1, 1, 2**54 + 1, -(2**54 + 3)]
        expected = (
            x.astype(np.float64) * float.fromhex("0x1.921fb54442d18p-63")
        ).astype(np.float32)
        np.testing.assert_array_equal(self.unary(code, x), expected)

    def unary(self, code, x):
        _, kernel, _ = ptx.compile_module(code)
        out = torch.zeros(len(x), device="mps")
        kernel.launch((len(x) // 256,), (256,), [torch.from_numpy(x).to("mps"), out])
        return out.cpu().numpy()

    def test_funnel_shifts_modulo_word_width(self):
        from metalport.compiler import from_llvm

        code = """declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i64 @llvm.fshl.i64(i64, i64, i64)
define ptx_kernel void @funnel(ptr %a, ptr %b, ptr %c, ptr %d) {
    %i = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
    %p = getelementptr i64, ptr %a, i32 %i
    %q = getelementptr i64, ptr %b, i32 %i
    %r = getelementptr i64, ptr %c, i32 %i
    %s = getelementptr i64, ptr %d, i32 %i
    %x = load i64, ptr %p
    %y = load i64, ptr %q
    %z = load i64, ptr %r
    %v = call i64 @llvm.fshl.i64(i64 %x, i64 %y, i64 %z)
    store i64 %v, ptr %s
    ret void
}"""
        rng = np.random.default_rng(105239)
        words = rng.integers(0, 2**64, (3, 512), dtype=np.uint64)
        words[2, :256] = np.arange(256)
        inputs = [torch.from_numpy(row.view(np.int64)).to("mps") for row in words]
        mask = (1 << 64) - 1
        for fn in ("fshl", "fshr"):
            plan = from_llvm(code.replace("fshl", fn), "funnel")
            dest = torch.zeros_like(inputs[0])
            plan.launch((1,), (512,), [*inputs, dest])
            expected = []
            for x, y, k in words.T.tolist():
                n = k % 64
                shift = 64 - n if fn == "fshl" else n
                expected.append(((x << 64 | y) >> shift) & mask)
            np.testing.assert_array_equal(
                dest.cpu().numpy().view(np.uint64), np.array(expected, dtype=np.uint64)
            )

    def test_optional_pointer_keeps_word_storage(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import metalport
        from metalport import cupy_ops as cp
        from metalport.compiler import use_compiler

        text = """.version 8.5
.target sm_89
.address_size 64
.visible .entry optional(.param .u64 src, .param .u64 bias, .param .u64 out)
{
.reg .b64 %d<6>;
.reg .b32 %r<2>;
.reg .f32 %f<3>;
.reg .pred %p<1>;
ld.param.u64 %d0, [src];
ld.param.u64 %d1, [bias];
ld.param.u64 %d2, [out];
cvta.to.global.u64 %d3, %d0;
cvta.to.global.u64 %d4, %d1;
cvta.to.global.u64 %d5, %d2;
ld.global.u32 %r0, [%d3];
mov.b32 %f0, %r0;
mov.f32 %f1, 0f3f800000;
setp.eq.u64 %p0, %d1, 0;
@%p0 bra update;
ld.global.f32 %f1, [%d4];
update:
add.f32 %f2, %f0, %f1;
st.global.f32 [%d5], %f2;
ret;
}
"""
        with TemporaryDirectory() as tmp, use_compiler(), metalport.enable("mps"):
            path = Path(tmp) / "optional.ptx"
            path.write_text(text)
            op = cp.RawModule(path=str(path)).get_function("optional")
            self.assertIsNotNone(op.compiled.nullable_ir)
            original = op.compiled
            x = torch.tensor([-4.0, 2.75, 9.0], device="mps")
            bias = torch.tensor([2.0], device="mps")
            y = torch.zeros_like(bias)
            for val, expected in [
                (cp.asarray(bias), 4.75),
                (None, 3.75),
                (cp.asarray(bias), 4.75),
            ]:
                op((1,), (1,), (cp.asarray(x[1:2]), val, cp.asarray(y)))
                self.assertEqual(y.item(), expected)
                self.assertIs(op.compiled, original)
            with self.assertRaises(Unsupported):
                op((1,), (1,), (None, None, cp.asarray(y)))
            self.assertEqual(y.item(), 4.75)
