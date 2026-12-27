"""Every half read by a cooperative multiply must be initialized once."""

from hashlib import sha256
import os
from pathlib import Path
import unittest

from validation.gguf import build_expert_active_tiles as active


class ActiveTileTest(unittest.TestCase):
    def test_every_route_count(self):
        for count in range(65):
            writes = []
            for t in range(128):
                for side in (0, 1):
                    if count > (t // 64) * 16 + side * 32:
                        first = side * 1024 + 8 * t
                        writes.extend(range(first, first + 8))
            read = [tile * 512 + offset for tile in range(4) if count > tile * 16
                    for offset in range(512)]
            self.assertEqual(sorted(writes), read)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            active.patch_sources({}, "invalid")

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044 sources")
    def test_only_input_transfers(self):
        folder = Path(os.environ["MP_TEST_METAL_SRC"])
        raw = {}
        for name, digest in active.HASHES.items():
            data = (folder / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        for mode, parent, kernels in (("activeTiles", "control", 1), ("tokenTiles", "tokenPrompt", 2)):
            before = active.build_token_plan.patch_sources(raw, parent)
            after = active.patch_sources(raw, mode)
            self.assertEqual({k for k in before if after[k] != before[k]}, {active.MATMUL})
            new, old = after[active.MATMUL], before[active.MATMUL]
            self.assertEqual(new.count("if (need_lo)"), 2 * kernels)
            self.assertEqual(new.count("if (need_hi)"), 2 * kernels)
            for anchor in ("threadgroup_barrier(", "mm.run(", "sum3.store("):
                self.assertEqual([l for l in old.splitlines() if anchor in l],
                                 [l for l in new.splitlines() if anchor in l])
            with self.assertRaises(ValueError):
                active.restrict_tiles(old.replace("count > 48", "count > 47"), "kernel_mp_expert_pair")
