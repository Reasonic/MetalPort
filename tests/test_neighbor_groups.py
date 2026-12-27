"""Check Q6 row ownership and verify that the original reduction is intact."""

from hashlib import sha256
import os
from pathlib import Path
import unittest

from validation.gguf import build_neighbor_groups as ng


class NeighborGroupsTest(unittest.TestCase):
    def test_grid(self):
        for groups in (1, 2, 4):
            for count in (256, 260, 264, 512, 8192):
                if count % max(4, 2 * groups):
                    self.assertEqual((groups, count), (4, 260))
                    continue
                rows = [(block * groups + simd) * 2 + row
                        for block in range(count // (2 * groups))
                        for simd in range(groups) for row in range(2)]
                self.assertEqual(rows, list(range(count)))

    def test_reject_unknown(self):
        with self.assertRaises(ValueError):
            ng.patch_sources({}, "pair2g0")
        with self.assertRaises(ValueError):
            ng.change_width("", 1)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044 sources")
    def test_dispatch_only(self):
        folder = Path(os.environ["MP_TEST_METAL_SRC"])
        raw = {}
        for name, digest in ng.HASHES.items():
            data = (folder / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        for mode, groups in ng.WIDTHS.items():
            with self.subTest(mode=mode):
                if mode.startswith("plan"):
                    base = ng.build_neighbor_plan.patch_sources(raw, "neighborPlan2")
                else:
                    base = ng.build_q6_neighbors.patch_sources(raw, "neighborPair2")
                src = ng.patch_sources(raw, mode)
                self.assertEqual({k for k in base if base[k] != src[k]}, {ng.DEVICE})
                host = src[ng.DEVICE]
                end = host.index('suffix = "_tokens_halves";')
                guard = host[host.rindex("    if (verify_width == ne11", 0, end):end]
                self.assertIn(f"nsg = {groups};", guard)
                self.assertIn("nr0 = 2;", guard)
                self.assertIn("ne01 % 8 == 0" if groups == 4 else "ne01 % 4 == 0", guard)
                self.assertIn("ne11 == 4 || ne11 == 8", guard)
                with self.assertRaises(ValueError):
                    ng.change_width(host, groups)
