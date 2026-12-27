import hashlib
import os
from pathlib import Path
import unittest

import numpy as np
from validation.gguf import build_expand_gate as trial


class ExpandGate(unittest.TestCase):
    def test_broadcast(self):
        rng = np.random.default_rng(57)
        for streams in (2, 4, 8):
            x = rng.standard_normal((5, 1, 2048), dtype=np.float32)
            g = rng.standard_normal((5, streams, 1), dtype=np.float32)
            ref = np.repeat(x, streams, axis=1)*g
            rows = np.arange(5*streams)
            got = x[rows//streams,0,:]*g.reshape(-1,1)
            self.assertEqual(got.tobytes(), ref.tobytes())

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned(self):
        raw = {}
        for name, expected in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        src = trial.patch_sources(raw, "expandGate")
        self.assertIn(trial.PATTERN,src[trial.TABLE])
        self.assertIn(trial.ENCODE,src[trial.HOST])
        self.assertIn(trial.SHADER,src[trial.NORM])
