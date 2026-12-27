from hashlib import sha256
import os
from pathlib import Path
import unittest

import numpy as np
from validation.gguf import build_stable_max as trial


class StableMax(unittest.TestCase):
    def test_streaming(self):
        rng = np.random.default_rng(152)
        prev = np.full(8, -1e30, dtype=np.float32)
        state = np.zeros((8, 257), dtype=np.float32)
        trial_state = state.copy()
        skipped = 0
        for n in [32]*63 + [13]:
            scores = rng.standard_normal((8, n), dtype=np.float32)
            current = np.maximum(prev, scores.max(axis=1))
            scale = np.exp(prev - current)
            stable = (prev == current) & np.isfinite(prev)
            skipped += int(stable.sum())
            delta = rng.standard_normal(state.shape, dtype=np.float32)
            delta[:, 0] = np.exp(scores-current[:, None]).sum(axis=1)
            state = state*scale[:, None]+delta
            trial_state[~stable] *= scale[~stable, None]
            trial_state += delta
            self.assertEqual(state.tobytes(), trial_state.tobytes())
            prev = current
        self.assertGreater(skipped, 0)
        self.assertLess(skipped, 512)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned(self):
        raw = {}
        for name, expected in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        src = trial.patch_sources(raw, "stableMax")
        self.assertEqual(src[trial.VEC].count(trial.SKIP), 1)
        src[trial.VEC] = src[trial.VEC].replace(trial.SKIP, trial.RESCALE)
        self.assertEqual(src, trial.build_proof.patch_sources(raw, "control"))
