"""Check exact lane identities for the one-exchange Q6 schedule."""

from hashlib import sha256
import os
from pathlib import Path
import unittest

from validation.gguf import build_q6_neighbors as q6


class NeighborTest(unittest.TestCase):
    def test_all_reduction_inputs(self):
        for pitch in (256, 259, 1024):
            for quartet in (0, 4):
                for index in range(16):
                    def pair(tid, side):
                        k = 128 * (tid // 8) + 4 * (tid % 8) + 32 * (index % 4) + index // 4
                        return tuple(k + (quartet + side * 2 + t) * pitch for t in (0, 1))

                    old = [pair(i % 16, i // 16) for i in range(32)]
                    new = [pair(i // 2, i % 2) for i in range(32)]
                    for i in range(32):
                        prior = old[i // 2] + old[i // 2 + 16]
                        current = new[i] + new[i ^ 1]
                        self.assertEqual(current if i % 2 == 0 else (0,) * 4,
                                         prior if i % 2 == 0 else (0,) * 4)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            q6.patch_sources({}, "neighborPair8")

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044 sources")
    def test_only_lane_mapping_changes(self):
        folder = Path(os.environ["MP_TEST_METAL_SRC"])
        raw = {}
        for name, digest in q6.HASHES.items():
            data = (folder / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        for mode, parent in q6.SCHEDULES.items():
            before = q6.build_q6_token_halves.patch_sources(raw, parent)
            after = q6.patch_sources(raw, mode)
            self.assertEqual({k for k in before if before[k] != after[k]}, {q6.MV})
            body = after[q6.MV].split("void kernel_mul_mv_q6_K_f32_tokens_halves_impl(")[1].split("\n}")[0]
            self.assertEqual(body.count("simd_shuffle("), 1)
            self.assertIn("ushort(tiisg ^ 1)", body)
            self.assertIn("simd_sum(tiisg%2 ? float4(0.f) : lanes)", body)
            with self.assertRaises(ValueError):
                q6.adjacent(before[q6.MV].replace("float4(0.f) : lanes", "lanes : float4(0.f)"))
