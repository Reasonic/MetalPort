import hashlib
import os
from pathlib import Path
import unittest

from validation.gguf import build_discovery_reserve as trial
from validation.gguf.build_prefill import CONTEXT, HOST, VEC
from validation.gguf.build_prefill_v2 import MATMUL


class Reserve(unittest.TestCase):
    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044 sources")
    def test_isolation(self):
        raw = {}
        for name, digest in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        base = trial.patch_sources(raw, "control")
        for mode, keys in (("proofGraphWalk", {CONTEXT}), ("proofAlignedQ8", {HOST, MATMUL}),
                           ("proofQueryInputs", {VEC})):
            with self.subTest(mode=mode):
                alt = trial.patch_sources(raw, mode)
                self.assertEqual({k for k, v in base.items() if alt[k] != v}, keys)
                if VEC in keys:
                    self.assertIn("float4(half4(src[tiisg + j*32]))", alt[VEC])
                if HOST in keys:
                    self.assertIn("ne00%64 == 0", alt[HOST])
                    self.assertIn("K%64 == 0", alt[MATMUL])
                if CONTEXT in keys:
                    self.assertIn("n_cb!=1 || ctx->abort_callback!=NULL || ctx->capture_compute>=0", alt[CONTEXT])
