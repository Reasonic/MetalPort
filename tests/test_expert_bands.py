"""CPU launch coverage for the opt-in Metal route and column grid."""

from itertools import product
from pathlib import Path
import unittest

from validation.gguf.build_expert_bands import BANDS, HOST, LAUNCH, MATMUL, apply


class BandTests(unittest.TestCase):
    def test_ragged_coverage(self):
        for height, width in BANDS.values():
            for limit, outputs in product((1, 5, 16, 63, 257), (1, 31, 32, 33, 256, 521)):
                for used in {0, limit // 2, limit}:
                    hits = []
                    for z, y, x in product(
                        range((limit - 1) // height + 1),
                        range((outputs - 1) // (32 * width) + 1),
                        range(height * width),
                    ):
                        r, c = z * height + x % height, y * width + x // height
                        if r < used and c <= (outputs - 1) // 32:
                            hits.append((r, c))
                    self.assertEqual(
                        sorted(hits), list(product(range(used), range((outputs + 31) // 32)))
                    )

    def test_early_return_and_scope(self):
        shader = (Path(__file__).resolve().parents[1] / "metalport/gguf/expert_pair.metal").read_text()
        src = {HOST: LAUNCH, MATMUL: shader}
        self.assertIs(apply(src, "control"), src)
        for mode in BANDS:
            result = apply(dict(src), mode)
            body = result[MATMUL]
            self.assertLess(body.index("out_tile >"), body.index("descriptor ="))
            self.assertEqual(body[body.index("    for (int k ="):], shader[shader.index("    for (int k ="):])
        with self.assertRaises(ValueError):
            apply(dict(src), "invalid")
        with self.assertRaises(ValueError):
            apply({HOST: LAUNCH, MATMUL: shader.replace("tgpig.x", "x")}, next(iter(BANDS)))
