from hashlib import sha256
import os
from pathlib import Path
import unittest

from validation.gguf import build_dispatch_bound as trial


class Bound(unittest.TestCase):
    def test_limit(self):
        for experts in (1, 2, 8, 256, 512):
            for n in (1, 32, 63, 64, 65, 255, 256, 257, 2044*8, 2048*8):
                active = min(n, experts)
                bound = active + (n-active)//64
                self.assertLessEqual(bound, min(n, (n+31)//32+active-1))
                for k in range(1, active+1):
                    self.assertLessEqual(k+(n-k)//64, bound)
                sizes = [1]*(active-1) + [n-active+1]
                self.assertEqual(bound, sum((s+63)//64 for s in sizes))

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_dispatch(self):
        raw = {}
        for name, expected in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        src = trial.patch_sources(raw, "dispatchBound")
        host = src[trial.HOST]
        self.assertIn("max_tiles, (ne01+31)/32", host)
        self.assertIn("max_tiles,(args.ne0+63)/64", host)
        src[trial.HOST] = host.replace(trial.NEW, trial.OLD)
        self.assertEqual(src, trial.build_proof.patch_sources(raw, "control"))
