"""Prove activation, SIMD reduction and output coverage for Q6 token pairs."""

import hashlib
import os
from pathlib import Path
import unittest

from validation.gguf import build_q6_token_halves as kernel


class TokenHalfTest(unittest.TestCase):
    def test_load_and_shuffle(self):
        for pitch in (256, 259, 1024):
            for quartet in (0, 4):
                seen = set()
                for l in range(4):
                    for g in range(4):
                        pairs = []
                        for lane in range(32):
                            tid = lane % 16
                            k = 128 * (tid // 8) + 4 * (tid % 8) + l + 32 * g
                            col = quartet + 2 * (lane // 16)
                            values = (k + col * pitch, k + (col + 1) * pitch)
                            pairs.append(values)
                            seen.update(values)
                        for lane in range(32):
                            src = lane // 2
                            values = pairs[src] + pairs[src + 16]
                            k = 128 * (lane // 16) + 4 * ((lane // 2) % 8) + l + 32 * g
                            reference = tuple(k + (quartet + t) * pitch for t in range(4))
                            self.assertEqual(values, reference)
                self.assertEqual(len(seen), 4 * 256)

    def test_output_coverage(self):
        for rows, groups in ((2, 2), (4, 4)):
            for count in (256, 768, 1024):
                for columns in (4, 8):
                    addresses = [
                        (x * groups + sg) * rows + r + (4 * y + c) * count
                        for x in range(count // (rows * groups))
                        for sg in range(groups)
                        for r in range(rows)
                        for y in range(columns // 4)
                        for c in range(4)
                    ]
                    self.assertEqual(sorted(addresses), list(range(count * columns)))

    def test_decline_unexpected_schedule(self):
        with self.assertRaises(ValueError):
            kernel.patch_sources({}, "unsupported")
        for rows in (1, 2, 4, 8):
            with self.assertRaises(ValueError):
                kernel.token_halves("", rows)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044 sources")
    def test_transform(self):
        folder = Path(os.environ["MP_TEST_METAL_SRC"])
        raw = {}
        for name, sha in kernel.HASHES.items():
            data = (folder / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), sha)
            raw[name] = data.decode()
        for mode, (parent, rows) in kernel.SCHEDULES.items():
            before = kernel.row_halves(raw, parent)
            after = kernel.patch_sources(raw, mode)
            self.assertEqual([k for k in before if before[k] != after[k]], [kernel.MV])
            entry = "void kernel_mul_mv_q6_K_f32_tokens_halves_impl("
            body = after[kernel.MV].split(entry)[1].split("\n}")[0]
            self.assertIn("float2 sumf[nr0]", body)
            self.assertEqual(body.count("simd_sum("), 1)
            self.assertIn("simd_sum(tiisg%2 ? float4(0.f) : lanes)", body)
            self.assertNotIn("side*nr0", body)
            with self.assertRaises(ValueError):
                kernel.token_halves(before[kernel.MV].replace("side = tiisg/16", "side = 0"), rows)
