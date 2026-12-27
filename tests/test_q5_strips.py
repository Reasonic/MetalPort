from hashlib import sha256
import os
from pathlib import Path
import unittest

from validation.gguf import build_q5_strips as strips


class Q5StripsTest(unittest.TestCase):
    def test_simd_groups_do_not_share_scratch(self):
        for group in range(4):
            writes = [
                (lane // 2) * 64 + lane % 2 * 16 + part * 32 + element
                for lane in range(group * 32, (group + 1) * 32)
                for part in range(2)
                for element in range(16)
            ]
            self.assertEqual(sorted(writes), list(range(group * 1024, (group + 1) * 1024)))

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044 sources")
    def test_fallback_and_dispatch(self):
        raw = {}
        for name, digest in strips.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        base = strips.patch_sources(raw, "control")
        trial = strips.patch_sources(raw, "np2privateStrip")
        key = strips.MATMUL
        self.assertEqual([f for f in trial if trial[f] != base[f]], [key])
        anchor = "    // Two adjacent Q5_K groups"
        a, b = base[key].index(anchor), trial[key].index(anchor)
        self.assertEqual(trial[key][:a] + trial[key][b:], base[key])
        branch = trial[key][a:b]
        self.assertIn("M%NRA == 0 && N%NRB == 0", branch)
        self.assertEqual(branch.count("simdgroup_barrier("), 2)
        self.assertNotIn("threadgroup_barrier(", branch)
