"""Check the machine-code forms produced by the wide atomic fixtures."""

import struct
import unittest

from metalport.compiler.sass_cfg import _wide_atomic, lower
from metalport.runtime import Unsupported


def program(instruction):
    # SM89 output for atomic_images.py's add-atom entry. The destination
    # aliases the old address pair, so reads must precede register writes.
    words = [
        (0xA0000017A02, 0xF00),
        (0x67919, 0x2100),
        (0x800077802, 0xF00),
        (0x460000047AB9, 0xA00),
        (0x37919, 0x2500),
        (0x3067A24, 0x78E0206),
        (0x5A0006047625, 0x78E0007),
        (0x404047981, 0xC1E1B00),
        (0x306027812, 0x78EC0FF),
        (0x580002027625, 0x78E0007),
        instruction,
        (0x5C0006067625, 0x78E0007),
        (0x206007986, 0xC101B04),
        (0x794D, 0x3800000),
        (0xFFFFFFF000007947, 0x383FFFF),
    ]
    code = b"".join(struct.pack("<QQ", *w) for w in words)
    return "\n".join(
        lower({352: (0, 8), 360: (1, 8), 368: (2, 8)}, code, [208], 10, {})
    )


class WideAtomic(unittest.TestCase):
    def test_address_and_result(self):
        word = 0x4020279A8
        mod = 0x81EE5C4
        self.assertIn("atom.global.add.u64", program((word, mod)))
        for field in (16, 24, 32, 40, 63):
            with self.subTest(field=field), self.assertRaises(Unsupported):
                program((word ^ (1 << field), mod))
        for field in (0, 1, 12):
            with self.subTest(field=field), self.assertRaises(Unsupported):
                program((word, mod ^ (1 << field)))

    def test_exact_architecture(self):
        for opcode, mod, direct, blackwell in (
            (0x73A8, 0x1F45FF, True, False),
            (0x79A8, 0x81EE5C4, False, False),
            (0x79A8, 0x81EF504, False, True),
        ):
            self.assertEqual(_wide_atomic(opcode, mod, direct, blackwell), "add.u64")
            self.assertIsNone(_wide_atomic(opcode, mod | (3 << 23), direct, blackwell))
            self.assertIsNone(_wide_atomic(opcode, mod ^ (1 << 12), direct, blackwell))
        self.assertIsNone(_wide_atomic(0x79A8, 0x81EE5C4, False, True))
        self.assertIsNone(_wide_atomic(0x79A8, 0x81EF504, False, False))
        self.assertEqual(_wide_atomic(0x798E, 0xF92E504, False, True), "xor.b64")
