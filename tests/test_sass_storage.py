"""Structural and numerical checks for the extended SM89 loader and lowering."""

from fractions import Fraction
import importlib.util
import math
import struct
import unittest

import numpy as np
import torch

from metalport.compiler import ptx, sass
from metalport.compiler.sass_calls import schedule_addresses, unpredicate
from metalport.compiler.sass_cfg import graph, lower, verify
from metalport.compiler.sass_reduction import distribute
from metalport.runtime import Unsupported
from test_binary import cubin


class Storage(unittest.TestCase):
    def test_malformed_sections(self):
        data = cubin()
        header = sass._ELF.unpack_from(data)
        for offset, fmt, value in (
            (header[6] + 10 * 64 + 24, "<Q", 0),
            (header[6] + 11 * 64 + 32, "<Q", 1 << 20),
            (header[5] + 56 + 40, "<Q", 1),
            (header[6] + 10 * 64 + 44, "<I", 1),
        ):
            changed = bytearray(data)
            struct.pack_into(fmt, changed, offset, value)
            with self.subTest(offset=offset), self.assertRaises(Unsupported):
                sass.translate(bytes(changed))

    def test_break_must_release_exact_suffix(self):
        words = [
            (0x6000007945, 0x3800000),
            (0x4000017945, 0x3800000),
            (0x10942, 0x3800000),
            (0x942, 0x3800000),
            (0x2000000947, 0x3800000),
            (0x17941, 0x3800000),
            (0x7941, 0x3800000),
            (0x794D, 0x3800000),
        ]
        # The two join targets are the instructions at 6 and 5.
        self.assertEqual(graph(words)[1], {4: 7})
        for j in (2, 3, 4):
            bad = words.copy()
            bad[j] = (bad[j][0] ^ 0x1000, bad[j][1])
            with self.assertRaises(Unsupported):
                graph(bad)
        with self.assertRaises(Unsupported):
            graph(words[:2] + words[2:4][::-1] + words[4:])

    def test_predicated_pair_spans_only_a_valid_join_declaration(self):
        words = [
            (0x1404088810, 0x7F5E0FF),
            (0x2000007945, 0x3800000),
            (0x05FF0B8210, 0x17FE4FF),
            (0x7941, 0x3800000),
            (0x794D, 0x3800000),
        ]
        edges, jumps = graph(words)
        expanded, _, targets, _, _ = unpredicate(words, edges, jumps, {}, grouped=True)
        self.assertEqual(targets, {0: 5, 4: 6})
        self.assertEqual(expanded[2], words[1])
        self.assertEqual(expanded[5], words[1])
        self.assertEqual(expanded[6], words[3])
        # A branch from outside the join cannot enter between the halves.
        branched = [(0x2000000947, 0x3800000), *words]
        with self.assertRaises(Unsupported):
            graph(branched)
        bad = words.copy()
        bad[1] = 0x1000007945, 0x3800000
        with self.assertRaises(Unsupported):
            graph(bad)

    def test_literal_pool_bounds_and_contents(self):
        params = sass.Arguments({352: (0, 8)})

        def read_literal(raw, value):
            params.literals = struct.pack("<I", value)
            words = [
                (0x460000047AB9, 0xA00),
                (0x400037802, 0xF00),
                (0x5800FF027625, 0x78E0203),
                (raw << 32 | 0xFF057624, 0x78E00FF),
                (0x502007986, 0xC101904),
                (0x794D, 0x3800000),
                (0xFFFFFFF000007947, 0x383FFFF),
            ]
            return "\n".join(
                lower(
                    params, b"".join(struct.pack("<QQ", *w) for w in words), [80], 8, {}
                )
            )

        self.assertIn("123456789", read_literal(0x800000, 123456789))
        for raw in (0x800001, 0x800100, 0x1000000):
            with self.assertRaises(Unsupported):
                read_literal(raw, 5)

    def test_uniform_address_carry_and_vector_store(self):
        words = [
            (0x460000067AB9, 0xA00),
            (0x580000047AB9, 0xA00),
            (0x27919, 0x2100),
            (0x1FFF037819, 0x11402),
            (0x402007C11, 0xF8010FF),
            (0x502017C11, 0x80F1403),
            *((j << 16 | 0x7802, 0xF00) for j in range(4, 8)),
            (0x400007986, 0xC101D06),
            (0x794D, 0x3800000),
            (0xFFFFFFF000007947, 0x383FFFF),
        ]

        def compile_words(items):
            return "\n".join(
                lower(
                    {352: (0, 8)},
                    b"".join(struct.pack("<QQ", *w) for w in items),
                    [176],
                    8,
                    {},
                )
            )

        self.assertEqual(compile_words(words).count("st.global.u32"), 4)
        for j, x, y in [
            (5, 1 << 32, 0),
            (5, 0, 1 << 11),
            (5, 0, 1 << 23),
            (10, 1 << 32, 0),
        ]:
            bad = words.copy()
            bad[j] = bad[j][0] ^ x, bad[j][1] ^ y
            with self.assertRaises(Unsupported):
                compile_words(bad)

    def test_predicate_and_data_dependencies_prevent_motion(self):
        add = (0x580000040A11, 0x78410FF)
        independent = (0xA05111223, 0xC)
        edges = {0: (1,), 1: (2,)}

        def schedule(instruction, labels=()):
            return schedule_addresses([add, instruction], edges, set(labels), {})

        self.assertEqual(schedule(independent), [independent, add])
        self.assertEqual(schedule(independent, [1]), [add, independent])
        for event in ((0xA04111223, 0xC), (0xA05112223, 0xC), (0xA05001223, 0xC)):
            self.assertEqual(schedule(event), [add, event])

    def test_reduction_requires_leader_mask_and_dead_result(self):
        seq = [
            (0x7919, 0),
            (0x67886, 0x38E0100),
            (0x5C00FF027624, 0x78E00FF),
            (0x6000772BD, 0x80E0000),
            (0x600057D09, 0x8000000),
            (0x5D00FF037624, 0x78E00FF),
            (0x700007C0C, 0xBF02070),
            (0x8947, 0x3800000),
            (0x50200798E, 0xC10E184),
            (0x794D, 0x3800000),
        ]

        def check(seq, labels=()):
            return distribute(seq, 0, {7: 9}, set(labels), 12)

        self.assertEqual(check(seq)[2:], (None, 0x5C00, 4))
        for pos, mask in [
            (3, 1 << 32),
            (5, 1 << 32),
            (6, 1 << 32),
            (7, 1 << 12),
            (8, 1 << 32),
        ]:
            bad = seq.copy()
            bad[pos] = bad[pos][0] ^ mask, bad[pos][1]
            with self.assertRaises(Unsupported):
                check(bad)
        with self.assertRaises(Unsupported):
            check(seq, [2])
        with self.assertRaises(Unsupported):
            check(seq + [(0x794D, 0x3800000)])

    def test_dynamic_guard_never_creates_an_address(self):
        edges = {0: (2, 1), 1: (2,), 2: ()}
        words = [(0x947, 0x3800000), (0x7802, 0xF00), (0x794D, 0x3800000)]
        checks = set()
        verify(
            edges,
            [{}, {}, {1: "word"}],
            [{}, {1: "word"}, {}],
            {},
            {},
            {},
            {},
            words=words,
            dynamic=checks,
        )
        self.assertEqual(checks, {(2, 1)})
        with self.assertRaises(Unsupported):
            verify(
                edges,
                [{}, {}, {2: "address", 3: "high"}],
                [{}, {2: "address", 3: "high"}, {}],
                {},
                {},
                {},
                {2: {2}},
                words=words,
                dynamic=set(),
            )


@unittest.skipUnless(
    importlib.util.find_spec("llvmlite") and torch.backends.mps.is_available(),
    "requires MPS compiler",
)
class Numerical(unittest.TestCase):
    @torch.inference_mode()
    def test_directed_double_product(self):
        text = """.version 8.5
.target sm_89
.address_size 64
.visible .entry product(.param .u64 x, .param .u64 y, .param .u64 out)
{
.reg .b32 %r<2>;
.reg .b64 %d<10>;
.reg .f64 %fd<3>;
mov.u32 %r0, %tid.x;
mul.wide.u32 %d6, %r0, 8;
ld.param.u64 %d0, [x];
ld.param.u64 %d1, [y];
ld.param.u64 %d2, [out];
cvta.to.global.u64 %d7, %d0;
cvta.to.global.u64 %d8, %d1;
cvta.to.global.u64 %d9, %d2;
add.s64 %d3, %d7, %d6;
add.s64 %d4, %d8, %d6;
add.s64 %d5, %d9, %d6;
ld.global.f64 %fd0, [%d3];
ld.global.f64 %fd1, [%d4];
mul.rp.f64 %fd2, %fd0, %fd1;
st.global.f64 [%d5], %fd2;
ret;
}
"""
        rng = np.random.default_rng(888723)
        x, y = rng.uniform(-8, 8, (2, 256))
        x[:4] = [0.0, -0.0, 1.0, 1 + 2**-52]
        y[:4] = [-1.0, -1.0, 2.0, 1 + 2**-52]
        expected = x * y
        count = 0
        for i, (a, b) in enumerate(zip(x, y)):
            if Fraction(expected[i]) < Fraction(a) * Fraction(b):
                expected[i] = math.nextafter(expected[i], math.inf)
                count += 1
        self.assertGreater(count, 70)
        _, plan, _ = ptx.compile_module(text)

        def words(z):
            return torch.from_numpy(z.view(np.int64)).to("mps")

        out = words(np.zeros_like(x))
        plan.launch((1,), (256,), [words(x), words(y), out])
        np.testing.assert_array_equal(out.cpu().numpy(), expected.view(np.int64))
