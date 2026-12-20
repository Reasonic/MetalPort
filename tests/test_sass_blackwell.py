"""Adversarial fixtures for 12.8 native images and control flow."""

from types import SimpleNamespace
import importlib.util
import struct
import unittest

from metalport.compiler import fatbin, sass_blackwell as bw, sass_cfg as cfg
from metalport.compiler.sass_bits import unused_upper_half
from metalport.compiler.sass_targets import decode, bank_offset
from metalport.runtime import Unsupported

ENTRY = (0xDF00FF017B82, 0x800)


def decoded(arch, *words):
    return list(
        struct.iter_unpack(
            "<QQ", decode(b"".join(struct.pack("<QQ", *w) for w in words), arch)
        )
    )


def native(arch=120, compat=bw.COMPAT[0], profile=None):
    # An envelope fixture, deliberately lacking executable sections.
    elf = bytearray(720)
    elf[:9] = bw.IDENT
    struct.pack_into("<QI", elf, 40, 64, 0x6000002 | ((profile or arch) << 8))
    struct.pack_into("<QQ", elf, 64 + 9 * 64 + 24, 704, 16)
    elf[-16:] = bw.COMPAT[0]
    extra = struct.pack("<II", 72, 16) + b"\0" + compat + bytes(7)
    img = (
        fatbin._IMAGE.pack(
            2, 0x101, 96, len(elf), 0, 64, 8, 1, arch, 0, 0, 0x1000011, 0, 0
        )
        + extra
        + elf
    )
    return struct.pack("<IHHQ", 0xBA55ED50, 1, 16, len(img)) + img


class Native(unittest.TestCase):
    def test_match_both_profile_and_compatibility(self):
        for a in bw.TARGETS:
            kind, raw = fatbin.unpack(native(a), 131072)
            self.assertEqual(kind, "cubin")
            self.assertEqual(raw[:9], bw.IDENT)
            self.assertTrue(bw.profile(a, struct.unpack_from("<I", raw, 48)[0]))
            self.assertFalse(bw.profile(a, 0x500 | a * 0x10001))
        for blob in (
            native(profile=100),
            native(arch=110),
            native(compat=bw.COMPAT[1]),
            native()[:-1],
        ):
            with self.assertRaises(Unsupported):
                fatbin.unpack(blob, 131072)

    def test_entry_uniform_zero_and_bank_offsets(self):
        for arch in bw.TARGETS:
            stack, zero = decoded(arch, ENTRY, (0xFF047290, 0xFFFE0FF))
            self.assertEqual(stack, (0xA0000017A02, 0xF00))
            self.assertEqual(zero, (0x3F047290, 0xFFFE03F))
            for malformed in (
                (0x3F047290, 0xFFFE0FF),
                (0xFF047290, 0xFFFE03F),
                (0x7941, 0x3800100),
            ):
                with self.assertRaises(Unsupported):
                    decoded(arch, ENTRY, malformed)
            with self.assertRaises(Unsupported):
                decoded(arch, (0xA00FF017B82, 0x800))
        self.assertEqual(bank_offset(0x7000, uniform=True), 0xE000)
        self.assertEqual(bank_offset(0xD600, uniform=False), 0x8200)
        for value in (0x6F01, 0x800000, 0x1200000):
            with self.assertRaises(Unsupported):
                bank_offset(value, uniform=True)

    def test_conflicting_carry_requires_a_proven_dead_path(self):
        words = [
            (0x1947, 0x3800000),
            (0, 0),
            (0x7947, 0x3800000),
            (0, 0),
            (0x1947, 0x3800000),
            (0, 0),
            (0, 0),
        ]
        edges = {0: (3, 1), 1: (2,), 2: (4,), 3: (4,), 4: (6, 5), 5: (6,), 6: ()}
        writes = [{}, {516: "predicate"}, {}, {516: "index-carry"}, {}, {}, {}]
        parents = cfg.predecessors(words, edges)

        def proof():
            return cfg.guarded_word(words, parents, writes, 5, 516, "predicate")

        self.assertTrue(proof())
        writes[3][513] = "predicate"
        self.assertFalse(proof())
        del writes[3][513]
        words[4] = (0x1947, 0x800000)
        self.assertFalse(proof())

    def test_partial_register_must_be_masked_on_every_path(self):
        reads = [{}, {4: "word"}, {5: "word"}, {5: "word"}, {}]
        writes = [{}, {5: "word"}, {5: "word"}, {}, {}]
        lines = [
            "",
            "add.u32 %r5, %r4, 1;",
            "and.b32 %r5, %r5, 65535;",
            "st.global.u32 [%d2], %r5;",
            "",
        ]
        edges = {0: (1,), 1: (2,), 2: (3,), 3: (4,), 4: ()}

        def proof():
            return unused_upper_half(
                0,
                4,
                edges,
                reads,
                writes,
                lines,
                dict(enumerate(range(5))),
                dict(enumerate(range(1, 6))),
            )

        self.assertTrue(proof())
        edges[1] = (2, 3)
        self.assertFalse(proof())
        edges[1] = (2,)
        lines[2] = "and.b32 %r5, %r5, 65536;"
        self.assertFalse(proof())


@unittest.skipUnless(importlib.util.find_spec("llvmlite"), "requires llvmlite")
class ConditionalClamp(unittest.TestCase):
    def test_single_predicate_and_exact_store(self):
        from llvmlite import binding
        from metalport.compiler.provenance import clamp_stores

        for gate, value, order, expected in (
            ("%g", "%x", False, True),
            ("%h", "%x", False, False),
            ("%g", "%n", False, False),
            ("%g", "%x", True, False),
        ):
            labels = (
                "label %write, label %done" if order else "label %done, label %write"
            )
            code = f"""declare i32 @llvm.umin.i32(i32,i32)
            define void @clamp(ptr %p, i32 %n, i1 %g, i1 %h) {{
            entry:
                %x = load i32, ptr %p
                br i1 %g, label %join, label %limit
            limit:
                %c = call i32 @llvm.umin.i32(i32 {value}, i32 %n)
                br label %join
            join:
                %y = phi i32 [ %n, %entry ], [ %c, %limit ]
                br i1 {gate}, {labels}
            write:
                store i32 %y, ptr %p
                br label %done
            done:
                ret void
            }}"""
            with binding.parse_assembly(code) as mod:
                mod.verify()
                fn = mod.get_function("clamp")
                args = list(fn.arguments)
                gen = SimpleNamespace(
                    segments={},
                    store_choices={},
                    load_choices={},
                    args=args,
                    ptr={args[0]: 0},
                    ops=[op for bb in fn.blocks for op in bb.instructions],
                )
                self.assertEqual(bool(clamp_stores(gen, {0})), expected)
