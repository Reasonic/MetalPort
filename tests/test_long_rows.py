from hashlib import sha256
import os
from pathlib import Path
import unittest

from validation.gguf import build_long_rows as rows


class LongRowsTest(unittest.TestCase):
    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044 sources")
    def test_only_long_reduction_changes(self):
        raw = {}
        for name, digest in rows.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        base = rows.patch_sources(raw, "control")
        trial = rows.patch_sources(raw, "longRowsLaunch")
        key = rows.build_delta_broadcast.DELTA
        self.assertEqual([k for k in base if base[k] != trial[k]], [key])
        before = "        if (args.ne22 >= 1024)"
        after = "        } else {\n        for (int t = 0; t < args.ne22;"
        for shader in (base[key], trial[key]):
            self.assertEqual(shader.count(before), 1)
            self.assertEqual(shader.count(after), 1)
            self.assertEqual(shader.count("{"), shader.count("}"))
            self.assertIn("constexpr int rows = 4;", shader.split(before)[0])
        self.assertEqual(base[key].split(before)[0], trial[key].split(before)[0])
        self.assertEqual(base[key].split(after)[1], trial[key].split(after)[1])
        loop = trial[key].split(before)[1].split(after)[0]
        self.assertIn("next_decay=exp(", loop)
        self.assertIn("simd_sum(projections)", loop)
        self.assertIn("simd_sum(scores)", loop)
