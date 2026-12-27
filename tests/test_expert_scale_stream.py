"""CPU tests for IQ4_XS metadata reuse across routed matrix products."""

from pathlib import Path
import unittest

from validation.gguf.build_expert_scale_stream import MATMUL, apply


class ScaleStream(unittest.TestCase):
    def test_stream_order_sign_and_reset(self):
        for position in range(8):
            for value in range(64):
                for block in range(3):
                    scales = [(value + (i - position) * 13 + block * 31) % 64 for i in range(8)]
                    low = bytes((a & 15) + ((b & 15) << 4) for a, b in zip(scales[::2], scales[1::2]))
                    high = sum((x >> 4) << (i * 2) for i, x in enumerate(scales))
                    stream = int.from_bytes(low, "little")
                    for x in scales:
                        self.assertEqual(((stream & 15) | ((high & 3) << 4)) - 32, x - 32)
                        stream >>= 4
                        high >>= 2
                    self.assertEqual((stream, high), (0, 0))

    def test_scope_and_rejection(self):
        path = Path(__file__).resolve().parents[1] / "metalport/gguf/expert_pair.metal"
        original = path.read_text()
        src = {MATMUL: original}
        self.assertIs(apply(src, "control"), src)
        result = apply(dict(src), "iq4scale8")[MATMUL]
        self.assertEqual(result.count("if (group == 0)"), 1)
        anchor = "const device uchar * codes ="
        self.assertEqual(original[original.index(anchor):], result[result.index(anchor):])
        with self.assertRaises(ValueError):
            apply(dict(src), "invalid")
        for change in ("k += 32", "src + k/256", "group/2"):
            with self.assertRaises(ValueError):
                apply({MATMUL: original.replace(change, "unexpected")}, "iq4scale8")
