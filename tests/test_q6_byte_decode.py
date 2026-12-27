import hashlib
import os
from pathlib import Path
import unittest

from validation.gguf import build_q6_byte_decode as trial


class Q6ByteDecode(unittest.TestCase):
    def test_packed(self):
        for n in range(256):
            for t in range(256):
                low = (n*0x01010101 ^ 0xff008113, n*0x01010101 ^ 0x76a01c1f)
                top = t*0x01010101 ^ 0x40183009
                for i in range(4):
                    u = (low[i%2] >> (i//2*4) & 0x0f0f0f0f) | ((top >> (i*2) & 0x03030303) << 4)
                    got = ((u+0x60606060)^0x80808080).to_bytes(4, "little")
                    expected = bytes((((low[i%2] >> (j*8+i//2*4) & 15) |
                                      ((top >> (j*8+i*2) & 3) << 4))-32) & 255 for j in range(4))
                    self.assertEqual(got, expected)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned(self):
        raw = {}
        for name, expected in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        src = trial.patch_sources(raw, "q6ByteDecode")
        self.assertEqual(src[trial.MV].count(trial.decode()), 1)
        before, after = src[trial.MV].split(trial.decode())
        ref = trial.patch_sources(raw, "control")
        self.assertTrue(ref[trial.MV].startswith(before))
        self.assertTrue(ref[trial.MV].endswith(after))
