import hashlib
import os
from pathlib import Path
import unittest

from validation.gguf import build_q8_pipeline as trial


class Q8Pipeline(unittest.TestCase):
    def test_pipeline(self):
        for width in (512, 544, 4096, 8192):
            pending = 0
            for k in range(0, width, 32):
                page = (k & 32)*64
                self.assertEqual(pending, k//32)
                if k:
                    self.assertEqual(abs(page-((k-32) & 32)*64), 2048)
                self.assertLessEqual(2*(page + 128*16), 8192)
                if k+32 < width:
                    pending = k//32+1
            self.assertEqual(pending, width//32-1)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned(self):
        raw = {}
        for name, expected in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        src = trial.patch_sources(raw, "q8Pipeline")
        self.assertIn("kernel_mul_mm_tensor<half, half, block_q8_0,    2,", src[trial.MATMUL])
        self.assertEqual(trial.PIPE.count("threadgroup_barrier"), 1)
        src[trial.MATMUL] = src[trial.MATMUL].replace(trial.PIPE, "")
        src[trial.HOST] = src[trial.HOST].replace(trial.ALLOC, trial.HOST_MARK)
        self.assertEqual(src, trial.build_proof.patch_sources(raw, "control"))
