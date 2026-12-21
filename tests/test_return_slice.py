import unittest

from benchmarks.field.return_slice import ReturnSlice


class SliceTests(unittest.TestCase):
    def test_diamond(self):
        lines = [
            "{",
            "ld.global.u32 %r0, [%d1];",
            "setp.ne.u32 %p0, %r0, 0;",
            "mov.u32 %r1, 0;",
            "@%p0 bra skip;",
            "mov.u32 %r1, 1;",
            "skip:",
            "setp.ne.u32 %p1, %r1, 0;",
            "@%p1 bra end;",
            "mov.u32 %r2, 0;",
            "end:",
            "ret;",
            "}",
        ]
        graph = ReturnSlice("\n".join(lines))
        self.assertEqual(graph.read_set(9)["memory"], [1])
        self.assertNotIn("memory", graph.read_set(11))

    def test_loop(self):
        ir = """{
mov.u32 %r0, 0;
again:
setp.ne.u32 %p0, %r0, 0;
@%p0 bra end;
ld.global.u32 %r0, [%d1];
bra again;
end:
ret;
}"""
        self.assertEqual(ReturnSlice(ir).read_set(4)["memory"], [5])

    def test_unknown_instruction(self):
        with self.assertRaises(ValueError):
            ReturnSlice("{\nunknown.u32 %r1, %r2;\nret;\n}")
