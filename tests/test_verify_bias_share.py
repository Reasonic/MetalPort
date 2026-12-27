from hashlib import sha256
import os
from pathlib import Path
import unittest

from validation.gguf import build_verify_bias_share as trial


class VerifyBiasShare(unittest.TestCase):
    def test_order_across_lanes(self):
        # Compare the full sequence of indices, including ordering within
        # each FP32 sum, before and after the shuffle.
        def terms(lane):
            ix, it = (lane % 16) // 8, lane % 8
            base = ix*256 + 64*(it//4) + 8*(it%4)
            return [list(range(base+k, base+k+8)) for k in [0, 32, 128, 160]]
        owners = [terms(i)[2*(i//16):2*(i//16)+2] for i in range(32)]
        for i in range(32):
            a, b = owners[i], owners[i ^ 16]
            self.assertEqual(terms(i), a+b if i < 16 else b+a)
        self.assertEqual(sorted(x for lane in owners for group in lane for x in group), list(range(512)))

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned(self):
        raw = {}
        for name, expected in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        src = trial.patch_sources(raw, "verifyBiasShare")
        shader = src[trial.MV]
        self.assertEqual(shader.count(trial.SHARED), 1)
        self.assertIn("mp_joint_dot<4>(a, src0, src1", shader)
        self.assertIn('bind("kernel_mp_joint_down");', src["ggml-metal-ops.cpp"])
        src[trial.MV] = shader.replace(trial.SHARED, trial.ORIGINAL)
        self.assertEqual(src, trial.build_proof.patch_sources(raw, "control"))
        with self.assertRaises(ValueError):
            trial.transform(src[trial.MV].replace("(tiisg%16)/8", "tiisg/8"))
