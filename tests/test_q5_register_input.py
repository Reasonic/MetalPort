import hashlib
import os
from pathlib import Path
import random
import unittest

from validation.gguf import build_q5_register_input as trial


class RegisterInput(unittest.TestCase):
    def test_mapping(self):
        rng = random.Random(8163)
        for _ in range(16):
            lo, hi = rng.randbytes(128), rng.randbytes(32)
            ref = []
            for group in range(8):
                for i in range(0, 32, 4):
                    pos = (group//2)*32+i
                    code = (int.from_bytes(lo[pos:pos+4], "little") >> (4*(group%2))) & 0x0f0f0f0f
                    top = (int.from_bytes(hi[i:i+4], "little") >> group) & 0x01010101
                    ref.extend((code | (top << 4)).to_bytes(4, "little"))
            for k in range(0, 256, 64):
                for col in range(64):
                    g, j = (k%256+col)//32, col%32
                    word = (lo[g//2*32+j] >> (4*(g&1)) & 15) | ((hi[j] >> g & 1) << 4)
                    self.assertEqual(word, ref[k+col])

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_fallback(self):
        raw = {}
        for name, expected in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        src = trial.patch_sources(raw, "q5RegisterInput")
        self.assertIn("rhs.get_capacity()*NUM_THREADS == NRA*64", trial.REGISTER)
        self.assertIn("ra+NRA <= M && rb+NRB <= N", trial.REGISTER)
        self.assertEqual(src[trial.MATMUL].count(trial.REGISTER), 1)
        src[trial.MATMUL] = src[trial.MATMUL].replace(trial.REGISTER, "")
        self.assertEqual(src, trial.build_proof.patch_sources(raw, "control"))
