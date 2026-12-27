import hashlib
import os
from pathlib import Path
import unittest

from validation.gguf import build_expert_direct as direct


class ExpertDirectTest(unittest.TestCase):
    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044 sources")
    def test_path(self):
        raw = {}
        for name, digest in direct.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        a, b = [direct.patch_sources(raw, m) for m in direct.MODES]
        key = direct.MATMUL
        self.assertEqual([k for k in a if a[k] != b[k]], [key])
        i = b[key].index("if (count == 64 && args.ne00")
        j = b[key].index("// Clamp inactive lanes", i)
        path = b[key][i:j]
        self.assertEqual(path.count("mm.run("), 4)
        self.assertNotIn("tokens +", path)
        self.assertIn("tensor<device S1,", path)
        self.assertTrue(a[key].endswith(b[key][j:]))
        self.assertEqual(path.count("{"), path.count("}"))

    def test_bounds(self):
        for width in [256, 512, 2048, 16384]:
            for offset in [0, 77]:
                for tile in range(4):
                    for row in range(16):
                        for k in [0, width - 32]:
                            direct_index = offset * width + k + 16 * tile * width + row * width
                            self.assertEqual(direct_index, (offset + tile * 16 + row) * width + k)
                            self.assertLess(direct_index + 31, (offset + 64) * width)
