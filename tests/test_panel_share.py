import hashlib
import os
from pathlib import Path
import unittest

from validation.gguf import build_panel_share as panel


class PanelShare(unittest.TestCase):
    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044 sources")
    def test_path(self):
        raw = {}
        for name, digest in panel.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        a, b = [panel.patch_sources(raw, m) for m in panel.MODES]
        key = panel.build_dense_reuse.MATMUL
        self.assertEqual([k for k in a if a[k] != b[k]], [key])
        self.assertIn("N%(2*NRB) == 0", b[key])
        self.assertIn("mm.run(next, weights, other);", b[key])
        for length in (512, 768, 2048):
            output = [2 * rb + offset for rb in range(0, length // 2, 128)
                      for offset in range(256)]
            self.assertEqual(output, list(range(length)))
