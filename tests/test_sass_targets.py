"""Target profiles and invariants on tiny instruction sequences."""

import struct
import importlib.util
import unittest
from types import SimpleNamespace

from metalport.compiler import sass, sass_cfg
from metalport.compiler.sass_calls import unpredicate
from metalport.compiler.sass_reduction import butterfly
from metalport.compiler.sass_targets import decode, resolve_yields, _CLEAR
from metalport.runtime import Unsupported
from test_binary import cubin


def encode(words):
    return b"".join(struct.pack("<QQ", *row) for row in words)


def one(word, mod, arch=75):
    return struct.unpack("<QQ", decode(encode([(word, mod)]), arch))


class Targets(unittest.TestCase):
    def test_require_consistent_profile(self):
        raw = bytearray(cubin())
        for flags in (0x500559, 0x590550, 0x500550, 0x460546, 0x570557, 0x010501):
            with self.subTest(flags=flags), self.assertRaises(Unsupported):
                struct.pack_into("<I", raw, 48, flags)
                sass.translate(bytes(raw))

    def test_direct_access(self):
        self.assertEqual(one(0x02047381, 0x1EE300), (0x3E02047981, 0xC1E1300))
        self.assertEqual(one(0x02047381, 0x1F4D00), (0x3E02047981, 0xC1EFD00))
        for word, mod in [
            (0x3E02047981, 0xC1EE900),
            (0x02047381, 0x1FE900),
            (0x02047381, 0x1E1900),
            (0x3E02047381, 0x1EE900),
        ]:
            with self.subTest(word=word, mod=mod), self.assertRaises(Unsupported):
                one(word, mod)

    def test_half_pair(self):
        for bits in [0, 0x80000000, 0x80008000, 0xC0003C00, 0x0001FBFF]:
            self.assertEqual(
                one(bits << 32 | 0xFF047435, 0x1FF, 80), (bits << 32 | 0x047802, 0xF00)
            )
        for bits in [0x7C00, 0x7E000001, 0xFFFF]:
            with self.assertRaises(Unsupported):
                one(bits << 32 | 0xFF047435, 0x1FF, 80)

    def test_entry_state(self):
        code = encode(_CLEAR)
        self.assertEqual(decode(code, 87), encode([(0x7918, 0)] * 20))
        for i in range(20):
            bad = bytearray(code)
            bad[16 * i + 8] ^= 1
            with self.assertRaises(Unsupported):
                decode(bad, 87)
        with self.assertRaises(Unsupported):
            decode(code[:-16], 87)
        with self.assertRaises(Unsupported):
            decode(code + encode([(0xFFFFFFE000007947, 0x383FFFF)]), 87)

    def test_yield_is_not_an_arbitrary_loop(self):
        # Two mask snapshots, retry when the first has a bit absent from
        # the second. The continuation goes back to instruction one.
        words = [
            (0x7918, 0),
            (0x7918, 0),
            (0x94D, 0x3800000),
            (0x87806, 0x38E0100),
            (0x7946, 0x3800000),
            (0x47886, 0x38E0100),
            (0x408FF7C12, 0xF800CFF),
            (0xFFFFFF9100008947, 0x383FFFF),
            (0xFFFFFFA000007947, 0x383FFFF),
        ]
        ready = words.copy()
        self.assertEqual(resolve_yields(ready, 75, 16, 3), 9)
        self.assertEqual(sass_cfg.graph(ready, yield_tail=True)[1], {8: 1})
        with self.assertRaises(Unsupported):
            sass_cfg.graph(ready)
        for i, bad in [
            (0, (0x3000007947, 0x3800000)),
            (3, (0x107806, 0x38E0100)),
            (5, (0x57886, 0x38E0100)),
            (6, (0x408FF7C12, 0xF8030FF)),
            (7, (0xFFFFFF9100009947, 0x383FFFF)),
        ]:
            modified = words.copy()
            modified[i] = bad
            with self.subTest(i=i), self.assertRaises(Unsupported):
                resolve_yields(modified, 75, 16, 3)

    def test_uniform_and_lane_guards(self):
        words = [(0x100048882, 0), (0x100048802, 0xF00), (0x794D, 0x3800000)]
        expanded, *_ = unpredicate(words, *sass_cfg.graph(words), {})
        self.assertEqual(len(expanded), 5)
        self.assertEqual(expanded[0][1] >> 43, 1)
        self.assertEqual(expanded[2][1] >> 43, 0)

    def test_butterfly_proof(self):
        w = [
            (0x7806, 0x38E0100),
            (0xFFFFFFFF0000780C, 0x3F02070),
            (0x3FFFF838C, 255),
            (0xD000008947, 0x3800000),
            (0xC201F0003007F89, 0xE0000),
            (0x87919, 0),
            (0x103007824, 0x78E0200),
            (0xFF0800720C, 0x3F02070),
            (0xC401F0000057F89, 0xE0000),
            (0x500057210, 0x7FFE0FF),
            (0xC801F0005027F89, 0xE0000),
            (0x105027824, 0x78E0202),
            (0xD001F0002077F89, 0xE0000),
            (0x102077824, 0x78E0207),
            (0xE001F0007067F89, 0xE0000),
            (0x607067210, 0x7FFE0FF),
            (0x6FFFF038C, 255),
            (0x7941, 0x3800000),
            (0x7B1D, 0x10000),
        ]
        value, dead = butterfly(w, 0, 16, {3: 17})
        self.assertEqual(value, 3)
        self.assertEqual(dead, {0, 8, 5, 2, 7, 6, 512})
        for idx in range(17):
            broken = w.copy()
            broken[idx] = (w[idx][0], w[idx][1] ^ 0x10000000)
            with self.subTest(idx=idx), self.assertRaises(Unsupported):
                butterfly(broken, 0, 16, {3: 17})
        with self.assertRaises(Unsupported):
            butterfly(w, 0, 16, {3: 17, 20: 8})
        with self.assertRaises(Unsupported):
            butterfly(w[:-1], 0, 16, {3: 17})


@unittest.skipUnless(importlib.util.find_spec("llvmlite"), "requires llvmlite")
class Clamp(unittest.TestCase):
    def test_prove_same_operands_and_same_pointer(self):
        from llvmlite import binding
        from metalport.compiler.provenance import clamp_stores

        for rel, lhs, rhs, ptr, ok in [
            ("ult", "%x", "%n", "%p", True),
            ("sgt", "%n", "%x", "%p", True),
            ("ult", "%n", "%x", "%other", False),
            ("ult", "%x", "1", "%p", False),
            ("eq", "%x", "%n", "%p", False),
        ]:
            code = f"""define void @clamp(ptr %p, ptr %other, i32 %n) {{
                %x = load i32, ptr %p
                %cmp = icmp {rel} i32 %x, %n
                %y = select i1 %cmp, i32 {lhs}, i32 {rhs}
                store i32 %y, ptr {ptr}
                ret void
            }}"""
            with binding.parse_assembly(code) as module:
                fn = module.get_function("clamp")
                ops = list(next(iter(fn.blocks)).instructions)
                args = list(fn.arguments)
                gen = SimpleNamespace(
                    segments={},
                    store_choices={},
                    load_choices={},
                    ops=ops,
                    args=args,
                    ptr={args[0]: 0, args[1]: 1},
                )
                self.assertEqual(bool(clamp_stores(gen, {0, 1})), ok)


if __name__ == "__main__":
    unittest.main()
