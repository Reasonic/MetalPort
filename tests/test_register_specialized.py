import hashlib
import os
from pathlib import Path
import unittest

from validation.gguf import build_register_specialized as trial


class Specialized(unittest.TestCase):
    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_specialized(self):
        raw = {}
        for name, expected in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        src = trial.patch_sources(raw, "registerSpecialized")
        old = trial.previous.patch_sources(raw, "registerStrip")
        shader = src[trial.MATMUL]
        self.assertEqual(shader.count(trial.GUARD), 1)
        self.assertLess(shader.index(trial.GUARD), shader.index("reg_op.template"))
        marker = trial.previous.checked.original.MARK
        self.assertEqual(shader.replace(trial.GUARD, "").replace("    }\n"+marker, marker), old[trial.MATMUL])
