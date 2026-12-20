"""PTX 8.7 ABI, bit-level arithmetic and malformed-input regression cases."""

import importlib.util
import unittest
from metalport.compiler import ptx
from metalport.runtime import Unsupported

KERNEL = """.version 8.7
.target sm_120
.address_size 64
.visible .entry upper(.param .u64 out, .param .align 4 .b8 pair[8])
{
.reg .b32 %r<6>;
.reg .b64 %d<6>;
ld.param.u64 %d1, [out];
cvta.to.global.u64 %d2, %d1;
ld.param.v2.u32 {%r1, %r2}, [pair];
mov.b64 %d3, {%r0, %r2};
shr.u64 %d4, %d3, 32;
cvt.u32.u64 %r3, %d4;
st.global.u32 [%d2], %r3;
ret;
}
"""


class BlackwellPTX(unittest.TestCase):
    def test_target_and_public_limits(self):
        for arch in (100, 101, 120):
            self.assertEqual(
                ptx.parse(KERNEL.replace("sm_120", f"sm_{arch}"))[0], "upper"
            )
        for old, new in [
            ("8.7", "8.6"),
            ("sm_120", "sm_89"),
            ("sm_120", "sm_109"),
            ("r<6>", "r<2049>"),
            ("r0, %r2", "r6, %r2"),
            ("r1, %r2", "r2, %r2"),
        ]:
            with self.subTest(new=new), self.assertRaises(Unsupported):
                ptx.parse(KERNEL.replace(old, new))

    def test_ignored_byte_requires_no_users(self):
        text = KERNEL.replace(".visible", ".global .align 1 .u8 flag;\n.visible")
        self.assertEqual(ptx.parse(text)[0], "upper")
        with self.assertRaises(Unsupported):
            ptx.parse(text.replace("[out]", "[flag]"))

    @unittest.skipUnless(importlib.util.find_spec("llvmlite"), "requires llvmlite")
    def test_only_high_half_is_observed(self):
        self.assertEqual(ptx.compile_module(KERNEL)[0], "upper")
        for old, new in [
            ("32;\ncvt", "31;\ncvt"),
            ("[pair]", "[pair+4]"),
            ("[pair]", "[pair+2]"),
            ("shr.u64", "mov.b64 %d5, %d3;\nshr.u64"),
        ]:
            with self.subTest(new=new), self.assertRaises(Unsupported):
                ptx.compile_module(KERNEL.replace(old, new))
