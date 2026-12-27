"""Confirm that the combined build contains exactly the two individual changes."""

from hashlib import sha256
import os
from pathlib import Path
import unittest

from validation.gguf import build_token_scale as combined
from validation.gguf.build_decode_rows import MV, DEVICE
from validation.gguf.build_prefill_v2 import MATMUL


class TokenScaleTest(unittest.TestCase):
    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            combined.patch_sources({}, "invalid")

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044 sources")
    def test_disjoint_changes(self):
        folder = Path(os.environ["MP_TEST_METAL_SRC"])
        raw = {}
        for name, expected in combined.HASHES.items():
            data = (folder / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        ref = combined.patch_sources(raw, "control")
        short = combined.build_q6_token_halves.patch_sources(raw, "tokenhalf4")
        prompt = combined.build_expert_scale_stream.patch_sources(raw, "iq4scale8")
        combo = combined.patch_sources(raw, "tokenScale")
        self.assertEqual({k for k in ref if ref[k] != short[k]}, {MV, DEVICE})
        self.assertEqual({k for k in ref if ref[k] != prompt[k]}, {MATMUL})
        self.assertEqual(combo, {**short, MATMUL: prompt[MATMUL]})
