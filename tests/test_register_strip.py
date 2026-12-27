import hashlib
import os
from pathlib import Path
import unittest

from validation.gguf import build_register_strip as trial


class Strip(unittest.TestCase):
    def test_no_duplication(self):
        for base in [0, 64, 12224]:
            rows = [base+16*g+i for g in range(4) for i in range(16)]
            self.assertEqual(rows, list(range(base, base+64)))

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned(self):
        raw = {}
        for name, expected in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        src = trial.patch_sources(raw, "registerStrip")
        ref = trial.patch_sources(raw, "control")
        marker = trial.checked.original.MARK
        before, after = src[trial.MATMUL].split(marker)
        self.assertEqual(after, ref[trial.MATMUL].split(marker)[1])
        self.assertIn("metal::execution_simdgroup> reg_op;", before)
        self.assertIn("ra + strip + int(coord[1])", before)
        self.assertIn("uint64_t(rb)*M + ra + strip,", before)
        self.assertIn("registerStrip-compile.txt", src[trial.checked.DEVICE])
