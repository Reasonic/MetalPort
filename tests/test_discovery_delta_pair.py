import hashlib
import os
from pathlib import Path
import unittest
import numpy as np
from validation.gguf import build_discovery_delta_pair as trial


def dot(a, b):
    out = np.zeros((4, 32), dtype=np.float32)
    for i in range(4):
        out += a[:, :, i] * b[:, i]
    return out


def reduce(x):
    for n in (16, 8, 4, 2, 1):
        x = x[:, :n] + x[:, n:]
    return x[:, 0]


class DeltaPair(unittest.TestCase):
    def test_pipeline(self):
        # Simulate a fixed FP32 tree per component. Device parity is separate.
        rng = np.random.default_rng(809)
        for n in (1, 2, 3, 1024, 1025):
            k, q = rng.normal(0, 0.07, (2, n, 32, 4)).astype("f")
            v = rng.normal(size=(n, 4)).astype("f")
            b, d = rng.random((2, n), dtype=np.float32)
            original = rng.normal(size=(4, 32, 4)).astype("f")

            def run(pair):
                a = original.copy()
                scores = []
                for t in range(n):
                    if not pair or t == 0:
                        a *= d[t]
                        p = reduce(dot(a, k[t]))
                    a += k[t] * ((v[t] - p) * b[t])[:, None, None]
                    s = dot(a, q[t])
                    if pair and t + 1 < n:
                        a *= d[t + 1]
                        both = reduce(np.stack([s, dot(a, k[t + 1])], axis=-1))
                        p = both[:, 1]
                        scores.append(both[:, 0])
                    else:
                        scores.append(reduce(s))
                return np.stack(scores).tobytes(), a.tobytes()

            self.assertEqual(run(False), run(True))

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires b13044")
    def test_pinned(self):
        raw = {}
        for name, digest in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        base = trial.patch_sources(raw, "control")
        self.assertEqual(
            base, trial.build_long_gate.patch_sources(raw, "longGateLaunch")
        )
        src = trial.patch_sources(raw, "deltaTimePair")
        self.assertEqual([k for k in src if src[k] != base[k]], [trial.DELTA])
        left, right = src[trial.DELTA].split(trial.PAIR)
        self.assertIn("if (args.ne22 >= 1024)", left)
        self.assertTrue(base[trial.DELTA].startswith(left))
        self.assertTrue(base[trial.DELTA].endswith(right))
        self.assertIn("if (FC_gated_delta_net_rep && args.keep)", right)
        self.assertIn("simd_sum(float2(score, proj))", trial.PAIR)
        self.assertIn("if (more) {\n                    acc[r] *= decay;", trial.PAIR)
