"""CPU checks for route-plan ablations on the pinned engine."""

from hashlib import sha256
import os
from pathlib import Path
import unittest

from validation.gguf import build_token_plan as plan
from validation.gguf.build_decode_rows import MV
from validation.gguf.build_fusion_v5 import TABLE
from validation.gguf.build_prefill import HOST
from validation.gguf.build_prefill_v2 import MATMUL


class TokenPlanTest(unittest.TestCase):
    def test_invalid(self):
        with self.assertRaises(ValueError):
            plan.patch_sources({}, "none")

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044 sources")
    def test_schedules(self):
        folder = Path(os.environ["MP_TEST_METAL_SRC"])
        raw = {}
        for name, digest in plan.HASHES.items():
            data = (folder / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        ref = plan.build_token_scale.patch_sources(raw, "tokenScale")
        self.assertEqual(plan.patch_sources(raw, "control"),
                         plan.build_token_scale.patch_sources(raw, "control"))
        for mode in plan.MODES[1:]:
            with self.subTest(mode=mode):
                src = plan.patch_sources(raw, mode)
                prompt, short = mode != "tokenVerify", mode != "tokenPrompt"
                self.assertIn("kernel_mul_mv_q6_K_f32_tokens_halves_impl", src[MV])
                self.assertEqual(src[MATMUL].count("nibble_stream >>= 4;"), 1 + int(prompt))
                self.assertEqual("kernel_mp_compact_glu" in src[MATMUL], prompt)
                self.assertEqual("bid_tpe.offs += room;" in src[HOST], prompt)
                self.assertEqual("ids_size <= room - desc" in src[HOST], prompt)
                self.assertEqual("ids->ne[1]!=4" in src[TABLE], short)
                self.assertEqual("ids->ne[1]<256" in src[TABLE], prompt)
                self.assertEqual(src[TABLE].count("static bool mp_joint_check("), 1)
                self.assertEqual(src[TABLE].count("static bool mp_verify_check("), int(prompt and short))
                if not prompt:
                    self.assertEqual(src[MATMUL], ref[MATMUL])
                if not short:
                    self.assertEqual(src[MV], ref[MV])
