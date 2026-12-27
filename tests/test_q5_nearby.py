import os
import unittest
from hashlib import sha256
from pathlib import Path
from validation.gguf import build_q5_nearby as near


class NearbyTest(unittest.TestCase):
    def test_coverage(self):
        for rows in (8192, 8200, 12288):
            hits = set()
            for x in range(rows // 8):
                for y in range(4):
                    for group in range(2):
                        first = 8*x + 4*(y & 1)
                        for r in range(4):
                            hits.add((first+r, (y & ~1)+group))
            self.assertEqual(hits, {(r,c) for r in range(rows) for c in range(4)})

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned sources")
    def test_wrapper_only(self):
        raw = {}
        for k, expected in near.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"])/k).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[k] = data.decode()
        base = near.patch_sources(raw, "control")
        alt = near.patch_sources(raw, "np2nearTokens")
        self.assertEqual([k for k in base if base[k] != alt[k]], [near.MV])
        def unwrap(s):
            a = s.index("kernel void kernel_mul_mv_q5_K_f32_team(")
            return s[:a]+s[s.index("\n}",a):]
        self.assertEqual(unwrap(base[near.MV]), unwrap(alt[near.MV]))
