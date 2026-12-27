from hashlib import sha256
import os
from pathlib import Path
import unittest

from validation.gguf import build_down_nibble as trial


class DownNibble(unittest.TestCase):
    def test_pair_reuse(self):
        for width in [256, 512, 768, 2048]:
            for lane in [0, 1]:
                reads = 0
                for k in range(0, width, 32):
                    group = k//32%8
                    if group%2 == 0:
                        cached = [(k//256, 32*(group//2)+16*lane+v) for v in range(16)]
                        reads += 1
                    self.assertEqual(cached, [(k//256, (k%256)//64*32+lane*16+v) for v in range(16)])
                self.assertEqual(reads, width//64)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned(self):
        raw = {}
        for name, expected in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        src = trial.patch_sources(raw, "downNibble")
        shader = src[trial.MATMUL]
        self.assertEqual(shader.count(trial.CACHE), 1)
        self.assertGreater(shader.index(trial.CACHE), shader.index(trial.START))
        src[trial.MATMUL] = shader.replace(trial.CACHE, trial.READ).replace("        uint4 words = uint4(0u);\n", "")
        self.assertEqual(src, trial.build_proof.patch_sources(raw, "control"))
