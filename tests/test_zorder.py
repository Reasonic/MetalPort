import hashlib
import os
from pathlib import Path
import unittest
from validation.gguf import build_zorder as trial


class ZOrder(unittest.TestCase):
    def test_bijection(self):
        for m,n in [(192,16),(32,16),(17,31),(15,128),(47,32),(1024,5)]:
            seen = set()
            for slot in range(m*n):
                a,b = slot%m,slot//m
                u,v = a & ~15,b & ~15
                if u+16 <= m and v+16 <= n:
                    z = (b&15)*16 + (a&15)
                    def unpack(t):
                        t &= 85
                        t = (t | (t>>1)) & 51
                        return (t | (t>>2)) & 15
                    a,b = u+unpack(z),v+unpack(z>>1)
                seen.add((a,b))
            self.assertEqual(seen,{(a,b) for a in range(m) for b in range(n)})

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_layout_only(self):
        raw = {}
        for name, expected in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        src = trial.patch_sources(raw, "denseZOrder")
        self.assertEqual(src[trial.MATMUL].count(trial.NEW), 1)
        src[trial.MATMUL] = src[trial.MATMUL].replace(trial.NEW, trial.OLD)
        self.assertEqual(src, trial.build_proof.patch_sources(raw, "control"))
