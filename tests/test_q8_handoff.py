import hashlib
import os
from pathlib import Path
import unittest
from validation.gguf import build_q8_handoff as trial


class Q8Handoff(unittest.TestCase):
    def test_ownership(self):
        before = [(c,r,g) for c in range(4) for r in range(2) for g in range(4)]
        packed = [[(c,r,g) for c in range(4)] for r in range(2) for g in range(4)]
        for c in range(4):
            for r in range(2):
                reference = [before[(c*2+r)*4+lane] if lane < 4 else 0 for lane in range(32)]
                gathered = [packed[r*4+lane][c] if lane < 4 else 0 for lane in range(32)]
                self.assertEqual(reference, gathered)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_scope(self):
        raw = {}
        for name, expected in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        src = trial.patch_sources(raw, "q8Handoff")
        ref = trial.patch_sources(raw, "control")
        self.assertEqual([k for k in ref if src[k] != ref[k]], [trial.MV])
        pre, post = src[trial.MV].split(trial.STAGE)
        self.assertTrue(ref[trial.MV].startswith(pre) and ref[trial.MV].endswith(post))
