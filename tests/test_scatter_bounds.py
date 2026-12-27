from hashlib import sha256
import os
from pathlib import Path
import unittest
from validation.gguf import build_scatter_bounds as trial


class Bounds(unittest.TestCase):
    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_coordinates(self):
        raw = {}
        for name, expected in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        shader = trial.patch_sources(raw, "scatterBounds")[trial.MATMUL]
        a = shader.index(trial.original.START)
        body = shader[a:shader.index("\n}", a)]
        self.assertNotIn(".get_mask", body)
        self.assertEqual(body.count("uint(xy[1]) < 16u && r < count && x < 64"), 4)
        self.assertEqual(body.count("get_multidimensional_index(slot)"), 4)
