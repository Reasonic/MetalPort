import hashlib
import os
from pathlib import Path
import unittest
from validation.gguf import build_register_scatter as trial


class RegisterScatter(unittest.TestCase):
    def test_scatter(self):
        for count in (1, 16, 17, 31, 32, 33, 48, 49, 64):
            for stride in [8, 12]:
                for width in [37, 64]:
                    ids = [(i*7)%64 for i in range(count)]
                    expected = [(j//8*stride+j%8,x) for j in ids for x in range(width)]
                    got = []
                    for panel in range(4):
                        for y in range(16):
                            r = panel*16+y
                            if r >= count:
                                continue
                            j = ids[r]
                            row = j if stride == 8 else j//8*stride+j%8
                            got.extend((row,x) for x in range(64) if x < width)
                    self.assertEqual(got, expected)
                    self.assertEqual(len(set(got)),len(got))

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_scope(self):
        raw = {}
        for name, expected in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        src = trial.patch_sources(raw, "registerScatter")
        ref = trial.patch_sources(raw, "control")
        a = src[trial.MATMUL].index(trial.START)
        b = src[trial.MATMUL].index("\n}", a)
        body = src[trial.MATMUL][a:b]
        self.assertEqual(body.count("mm.run("), 4)
        self.assertEqual(body.count(".get_multidimensional_index("), 4)
        self.assertEqual(body.count(".store(out"), 0)
        self.assertEqual(src[trial.MATMUL][:a], ref[trial.MATMUL][:a])
