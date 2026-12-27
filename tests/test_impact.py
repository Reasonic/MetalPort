"""CPU-only composition checks on b13044 before scheduling M5 Max screens."""

from hashlib import sha256
import os
from pathlib import Path
import unittest

from validation.gguf import build_impact as impact
from validation.gguf.build_prefill import CONTEXT
from validation.gguf.build_decode_rows import MV


class ImpactTest(unittest.TestCase):
    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            impact.patch_sources({}, "np2invalid")

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044 sources")
    def test_variants(self):
        folder = Path(os.environ["MP_TEST_METAL_SRC"])
        raw = {}
        for name, digest in impact.HASHES.items():
            data = (folder / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        base = impact.patch_sources(raw, "control")
        self.assertEqual(base, impact.build_neighbor_plan.patch_sources(raw, "neighborPlan2"))
        for mode in impact.MODES[1:]:
            with self.subTest(mode=mode):
                out = impact.patch_sources(raw, mode)
                self.assertTrue(out != base)
                self.assertEqual(set(out), set(base))
                self.assertIn("ushort(tiisg ^ 1)", out[MV])
                self.assertEqual("MPPHASE " in out[CONTEXT], mode == "traceNP2")
                if mode == "traceNP2":
                    self.assertEqual(base[MV], out[MV])
