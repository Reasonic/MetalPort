"""LLVM 20 and 22 expose different operand sequences for switch instructions."""

from importlib.util import find_spec
from types import SimpleNamespace
import unittest

from metalport.compiler.ir import _switch_cases
from metalport.runtime import Unsupported


class Switch(unittest.TestCase):
    def test_operand_layouts(self):
        label = SimpleNamespace(value_kind=SimpleNamespace(name="basic_block"))
        key = SimpleNamespace(
            value_kind=SimpleNamespace(name="constant_int"),
            type="i8",
            get_constant_value=lambda: 255,
        )
        text = "switch i8 %arg, label %skip [\n  i8 -1, label %a\n]"
        for operands in ([label], [key, label]):
            self.assertEqual(list(_switch_cases("i8", text, operands)), [(255, label)])
        for invalid in ([], [key], [key, key], [label, label]):
            with self.assertRaises(Unsupported):
                list(_switch_cases("i8", text, invalid))
        with self.assertRaisesRegex(Unsupported, "switch key"):
            list(_switch_cases("i8", text.replace("-1", "1"), [key, label]))

    @unittest.skipUnless(find_spec("llvmlite"), "needs optional compiler")
    def test_live_binding(self):
        from llvmlite import binding as llvm

        for bits in (8, 16, 32, 64):
            kind = f"i{bits}"
            module = llvm.parse_assembly(f"""
            define void @select_case({kind} %x) {{
            entry:
                switch {kind} %x, label %base [{kind} -2, label %a {kind} 10, label %b]
            base: ret void
            a: ret void
            b: ret void
            }}
            """)
            module.verify()
            instr = next(next(next(module.functions).blocks).instructions)
            cases = _switch_cases(kind, str(instr), list(instr.operands)[2:])
            self.assertEqual(
                [(key, dst.name) for key, dst in cases], [(2**bits - 2, "a"), (10, "b")]
            )
