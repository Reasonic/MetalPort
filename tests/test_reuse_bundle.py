"""The experiment must preserve the independent dispatch guards."""

import hashlib
import os
from pathlib import Path
import unittest

from validation.gguf import build_reuse_bundle as bundle
from validation.gguf.build_decode_rows import DEVICE
from validation.gguf.build_prefill import HOST


class ReuseBundleTest(unittest.TestCase):
    def test_mode(self):
        with self.assertRaises(ValueError):
            bundle.patch_sources({}, "unknown")

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044 sources")
    def test_guarded_paths(self):
        folder = Path(os.environ["MP_TEST_METAL_SRC"])
        raw = {}
        for name, sha in bundle.HASHES.items():
            data = (folder / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), sha)
            raw[name] = data.decode()
        before = raw.copy()
        self.assertEqual(bundle.patch_sources(raw, "control"), bundle.shared_sources(raw, "q5four"))
        for mode in bundle.MODES:
            src = bundle.patch_sources(raw, mode)
            self.assertEqual(raw, before)
            self.assertEqual(src[DEVICE].count('suffix = "_tokens_halves";'), int(mode.startswith("q6")))
            self.assertEqual(src[HOST].count('MP_COMPACT %'), int(mode in ("routeboth", "q6prompt", "q6both")))
            self.assertEqual(src[HOST].count('MP_JOINT %'), int(mode in ("routeboth", "q6verify", "q6both")))
            self.assertIn("MP_SHORT_GLU", src[HOST])
            self.assertIn("kernel_mp_expert_pair_iq4", src[HOST])
            if mode.startswith("q6"):
                pos = src[DEVICE].index('suffix = "_tokens_halves";')
                guard = src[DEVICE][src[DEVICE].rindex("if (verify_width", 0, pos):pos]
                for condition in ("ne00 == 256", "ne01 % 16 == 0", "ne11 == 4 || ne11 == 8",
                                  "ggml_is_contiguous(op->src[0])", 'strcmp(suffix,"_tokens") == 0'):
                    self.assertIn(condition, guard)
