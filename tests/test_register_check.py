import hashlib
import os
from pathlib import Path
import unittest
from validation.gguf import build_register_check as trial


class RegisterCheck(unittest.TestCase):
    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned(self):
        raw = {}
        for name, expected in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        src = trial.patch_sources(raw, "registerCheck")
        ref = trial.patch_sources(raw, "control")
        shader = src[trial.original.MATMUL]
        self.assertIn("if (rhs.get_capacity()*NUM_THREADS == NRA*64) {", shader)
        self.assertEqual(shader.count("{")-shader.count("}"), 0)
        self.assertEqual(shader.split(trial.original.MARK)[1], ref[trial.original.MATMUL].split(trial.original.MARK)[1])
        self.assertEqual(src[trial.DEVICE].count(trial.ERROR), 2)
        self.assertEqual(src[trial.DEVICE].replace(trial.ERROR, ""), ref[trial.DEVICE])
