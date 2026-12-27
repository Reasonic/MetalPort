"""Check the two-row Q6 selector and exact expert source composition."""

from hashlib import sha256
import os
from pathlib import Path
import unittest

from validation.gguf import build_neighbor_plan as plan
from validation.gguf import build_token_plan
from validation.gguf.build_decode_rows import DEVICE, MV


class NeighborPlanTest(unittest.TestCase):
    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            plan.patch_sources({}, "neighborPlan3")

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044 sources")
    def test_kernel_and_selector_move_together(self):
        folder = Path(os.environ["MP_TEST_METAL_SRC"])
        raw = {}
        for name, digest in plan.HASHES.items():
            data = (folder / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        self.assertEqual(plan.patch_sources(raw, "control"),
                         build_token_plan.patch_sources(raw, "control"))
        for mode in plan.MODES[1:]:
            with self.subTest(mode=mode):
                parent = "tokenPrompt" if mode == "neighborPrompt2" else "tokenPlan"
                reference = build_token_plan.patch_sources(raw, parent)
                src = plan.patch_sources(raw, mode)
                self.assertEqual({k for k in reference if src[k] != reference[k]}, {MV, DEVICE})
                if mode == "halfPlan2":
                    q6 = plan.build_q6_token_halves.patch_sources(raw, "tokenhalf2")
                else:
                    q6 = plan.build_q6_neighbors.patch_sources(raw, "neighborPair2")
                self.assertEqual(src[DEVICE], q6[DEVICE])
                marker = "void kernel_mul_mv_q6_K_f32_tokens_halves_impl("

                def kernel(shader):
                    start = shader.index(marker)
                    stop = shader.index("\n}", shader.index('[[host_name("kernel_mul_mv_q6_K_f32_tokens_halves")]]', start))
                    return shader[start:stop]

                self.assertEqual(kernel(src[MV]), kernel(q6[MV]))
                self.assertEqual(src[MV].replace(kernel(src[MV]), kernel(reference[MV])),
                                 reference[MV])
