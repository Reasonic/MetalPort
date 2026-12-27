from hashlib import sha256
import os
from pathlib import Path
import unittest
from validation.gguf import build_q5_groups as trial


class Groups(unittest.TestCase):
    def test_flags(self):
        for iq in [0, 1]:
            for h in range(256):
                lo = 1 << (2*iq)
                flags = [lo, lo << 1, lo << 4, lo << 5]
                self.assertEqual([bool(h & f) for f in flags],
                                 [bool(h >> (2*iq+4*(j//2)+j%2) & 1) for j in range(4)])
        for val in range(256):
            self.assertEqual((val & 15) + (val & 240), val)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned(self):
        raw = {}
        for name, expected in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        src = trial.patch_sources(raw, "q5Groups")
        ref = trial.patch_sources(raw, "control")
        self.assertEqual([k for k in ref if ref[k] != src[k]], [trial.MV])
        self.assertEqual(src[trial.MV].count(trial.DOT), 1)
        self.assertEqual(src[trial.MV].count(trial.LOAD), 1)
        self.assertTrue(ref[trial.MV].endswith(src[trial.MV].split(trial.DOT)[1]))
