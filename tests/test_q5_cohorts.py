"""Verify that remapping Q5 rows does not change a reduction or drop outputs."""

from hashlib import sha256
import os
from pathlib import Path
import unittest

from validation.gguf import build_q5_cohorts as q5


class CohortTest(unittest.TestCase):
    def test_invalid(self):
        with self.assertRaises(ValueError):
            q5.patch_sources({}, "cohort3")

    def test_grid_bijection(self):
        for groups in q5.GROUPS.values():
            for width in (4, 8):
                for blocks in (1, 7, 768):
                    actual = []
                    for x in range(blocks):
                        for y in range(width):
                            tile = x * groups + y % groups
                            for group in range(groups):
                                column = y // groups * groups + group
                                actual.append((tile, column))
                    expected = [(r, c) for r in range(blocks * groups) for c in range(width)]
                    self.assertEqual(sorted(actual), expected)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044 sources")
    def test_scalar_arithmetic(self):
        folder = Path(os.environ["MP_TEST_METAL_SRC"])
        raw = {}
        for name, digest in q5.HASHES.items():
            data = (folder / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        control = q5.patch_sources(raw, "control")
        for mode, groups in q5.GROUPS.items():
            src = q5.patch_sources(raw, mode)
            self.assertEqual({k for k in src if src[k] != control[k]}, {q5.MV, q5.DEVICE})
            host = src[q5.DEVICE]
            end = host.index('suffix = "_reuse";')
            guard = host[host.rindex("    if (verify_width == ne11", 0, end):end]
            for condition in ("ne11 == 4 || ne11 == 8", "nr1 == 1", "ne00 % 256 == 0",
                              "ggml_is_contiguous(op)", f"nsg = {groups};",
                              f"ne01 % (4*{groups}) == 0", f"ne11 % {groups} == 0"):
                self.assertIn(condition, guard)

            def body(shader, suffix):
                a = shader.index("void kernel_mul_mv_q5_K_f32" + suffix + "_impl(")
                return shader[shader.index("    const uint i12", a):shader.index("\n}", a)]

            self.assertEqual(body(src[q5.MV], "_reuse"), body(control[q5.MV], ""))
