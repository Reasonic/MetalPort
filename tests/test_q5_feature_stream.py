"""Feature-stream mapping checks. Set MP_TEST_METAL_SRC for pinned source tests."""

import hashlib
import os
from pathlib import Path
import unittest

from validation.gguf import build_q5_feature_stream as feature


class FeatureTests(unittest.TestCase):
    def test_order_and_stride(self):
        for blocks in (4, 5, 8, 16, 48):
            for lane in range(32):
                # Unordered and reordered lanes must visit the same addresses
                # before the final permutation back to the reduction tree.
                target = lane // 4 + 8 * (lane % 4)
                for row in (0, 1):
                    ref = []
                    got = []
                    for i in range(lane % 4, blocks, 4):
                        for item in range(8):
                            ref.append((i * 176 + row * blocks * 176,
                                        32 * (lane // 16) + 8 * ((lane // 4) % 4) + item))
                    for i in range(target // 8, blocks, 4):
                        for item in range(8):
                            got.append(((row * blocks + i) * 176,
                                        32 * ((target % 8) // 4) + 8 * (target % 4) + item))
                    self.assertEqual(got, ref)

    def test_invalid_inputs(self):
        for width in (1, 2, 4, 8):
            with self.assertRaises(ValueError):
                feature.stream("void kernel_mul_mv_q5_K_f32_reuse_impl() {\n}", width)
        with self.assertRaises(ValueError):
            feature.patch_sources({}, "bad")

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044 sources")
    def test_transformation(self):
        folder = Path(os.environ["MP_TEST_METAL_SRC"])
        raw = {}
        for name, sha in feature.HASHES.items():
            data = (folder / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), sha)
            raw[name] = data.decode()
        for mode, (schedule, columns) in feature.SCHEDULES.items():
            before = feature.lanes(raw, schedule)
            after = feature.patch_sources(raw, mode)
            self.assertEqual([key for key in before if before[key] != after[key]], [feature.MV])
            body = after[feature.MV].split("void kernel_mul_mv_q5_K_f32_reuse_impl(")[1].split("\n}")[0]
            self.assertEqual(body.count(f"const float{columns} v"), 4)
            self.assertEqual(body.count("sumy["), 9)
            self.assertEqual(body.count("acc1[row]["), 8)
            self.assertEqual(body.count("acc2[row]["), 8)
            self.assertNotIn("yl[", body)
            self.assertNotIn("yh[", body)
            self.assertIn("simd_sum(simd_shuffle(", body)
            with self.assertRaises(ValueError):
                feature.stream(before[feature.MV].replace("yl[l+0]", "unexpected"), columns)
