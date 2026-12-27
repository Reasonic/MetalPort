import hashlib
import os
from pathlib import Path
import unittest

import numpy as np

from validation.gguf import build_scale_broadcast as trial


class ScaleBroadcast(unittest.TestCase):
    def test_reduction_tree(self):
        rng = np.random.default_rng(124)
        for width in (32, 128, 256, 512, 1024):
            partial = np.zeros(32, dtype=np.float32)
            partial[:width//32] = rng.random(width//32, dtype=np.float32)
            def reduction(groups):
                p = np.tile(partial, (groups, 1))
                while p.shape[1] > 1:
                    p = p[:, ::2]+p[:, 1::2]
                return np.float32(1)/np.sqrt(p/np.float32(4*width)+np.float32(1e-5))
            ref = reduction(width//32)
            actual = reduction(1) if width >= 256 else ref
            self.assertEqual(ref.tobytes(), np.broadcast_to(actual, ref.shape).tobytes())

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned(self):
        raw = {}
        for name, expected in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        src = trial.patch_sources(raw, "scaleBroadcast")
        self.assertEqual(src[trial.NORM].count(trial.SHARED), 1)
        self.assertIn('"kernel_mp_residual_norm"', src['ggml-metal-ops.cpp'])
        self.assertLess(trial.SHARED.index("threadgroup_barrier"), trial.SHARED.index("scale = shared_scale;"))
        src[trial.NORM] = src[trial.NORM].replace(trial.SHARED, trial.ORIGINAL)
        self.assertEqual(src, trial.build_proof.patch_sources(raw, "control"))
