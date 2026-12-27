"""Check register reuse across all 256 Q5_K features per block."""

import os
from hashlib import sha256
from pathlib import Path
import unittest

from validation.gguf.build_q5_block_header import HASHES, MATMUL, MODES, patch_sources, stream
from metalport.gguf.build_tiles_v8 import OFFSETS, dense_tiles


class HeaderReuseTests(unittest.TestCase):
    def test_block_coverage(self):
        for width in (512, 768, 2048, 8192):
            indices = []
            for start in range(0, width, 256):
                for step64 in range(4):
                    k = start + 64 * step64
                    self.assertEqual(k // 256, start // 256)
                    for part in range(2):
                        group = 2 * step64 + part
                        self.assertEqual(group, k // 32 % 8 + part)
                        for offset in (0, 16):
                            for byte in range(16):
                                lo = 32 * step64 + offset + byte
                                hi = offset + byte
                                self.assertEqual(lo, k % 256 // 2 + offset + byte)
                                self.assertLess(lo, 128)
                                indices.append(start + group * 32 + hi)
            self.assertEqual(indices, list(range(width)))

    def test_source_and_guards(self):
        path = Path(__file__).resolve().parents[1] / "metalport/gguf/dense_pair.metal"
        original = dense_tiles(OFFSETS + "\n" + "\n".join("    " + line for line in path.read_text().splitlines()))
        self.assertEqual(stream(original, "control"), original)
        for mode in MODES[1:]:
            result = stream(original, mode)
            self.assertEqual(result.count("{"), result.count("}"))
            self.assertLess(result.index("uint4 high"), result.index("int step64"))
            self.assertEqual(result.count("mm.run("), 1)
            self.assertEqual(result.count("threadgroup_barrier("), 2)
            with self.assertRaises(ValueError):
                stream(original.replace("p->qh", "unexpected"), mode)
        with self.assertRaises(ValueError):
            stream(original, "invalid")

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044 sources")
    def test_pinned_transform(self):
        root = Path(os.environ["MP_TEST_METAL_SRC"])
        src = {}
        for key, expected in HASHES.items():
            data = (root / key).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            src[key] = data.decode()
        ref = patch_sources(src, "control")
        for mode in MODES[1:]:
            result = patch_sources(src, mode)
            self.assertEqual([k for k in result if ref[k] != result[k]], [MATMUL])
            self.assertEqual(result[MATMUL].count("{"), ref[MATMUL].count("{"))
            self.assertEqual(result[MATMUL].count("}"), ref[MATMUL].count("}"))
