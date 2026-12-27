"""CPU checks for compact expert transfer in route-local 32-column slabs."""

from hashlib import sha256
import os
from pathlib import Path
import unittest

from validation.gguf import build_expert_fold as fold


class ExpertFoldTests(unittest.TestCase):
    def test_packed_slab_handoff(self):
        # Exercise every descriptor length, including adjacent mixed tails.
        # Represent each half4 by its source address, independent of its bits.
        for width in (512, 768, 2048):
            offset = 73
            lengths = range(1, 65) if width == 512 else (1, 15, 16, 31, 32, 33, 48, 63, 64)
            for count in lengths:
                base = offset * width
                slab = [None] * (count * width // 4)
                for first in range(0, width, 32):
                    for tid in range(128):
                        for row in range(tid // 8, count, 16):
                            x = (tid % 8) * 4
                            address = base + first * count + row * 32 + x
                            index = (address - base) // 4
                            self.assertIsNone(slab[index])
                            slab[index] = (offset + row) * width + first + x
                loads = 0
                for k in range(0, width, 32):
                    panel = base + (k // 8) * count * 8
                    self.assertEqual(panel % 8, 0)
                    for tid in range(128):
                        for vec in (tid, tid + 128):
                            if vec >= count * 4:
                                continue
                            loads += 1
                            i = (panel - base + vec * 8) // 4
                            expected = (offset + vec // 4) * width + k + vec % 4 * 8
                            self.assertEqual(slab[i:i+2], [expected, expected+4])
                self.assertEqual(loads * 8, count * width)
                offset += count

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_dispatch_and_kernel_scope(self):
        raw = {}
        for path, expected in fold.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / path).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[path] = data.decode()
        base = fold.patch_sources(raw, "control")
        self.assertEqual(base, fold.build_proof.patch_sources(raw, "control"))
        trial = fold.patch_sources(raw, "expertFold")
        self.assertEqual([k for k in trial if trial[k] != base[k]], [fold.MATMUL])
        guards = base["ggml-metal-fusion.cpp"]
        for condition in ("ids->ne[1]<256", "w->ne[0]%256", "glu->ne[0]!=w->ne[0]",
                          "down->src[1]!=glu", "w->type!=GGML_TYPE_Q4_K"):
            self.assertIn(condition, guards)
        host = base[fold.HOST]
        g = host.index('next_down ? "kernel_mp_compact_glu"')
        d = host.index('"kernel_mp_compact_down"', g)
        self.assertIn("ggml_metal_op_concurrency_reset(ctx);", host[g:d])
        self.assertIn("ggml_metal_encoder_set_buffer(enc,bid_tpe,3);", host[d:])
        self.assertIn("ggml_metal_encoder_set_buffer(enc,bid_dst,2);", host[d:])
        old, new = base[fold.MATMUL], trial[fold.MATMUL]
        self.assertIn(fold.STORE, new)
        self.assertIn(fold.BASE, new)
        self.assertIn(fold.LOAD, new)
        # Compare every line after restoring the three addressing changes.
        a = old.index("        // Clamp inactive lanes", old.index(fold.DOWN))
        b = old.index("        threadgroup S0 * weights", a)
        c = old.index("            // Fetch both rows", b)
        e = old.index("            S0_4x4 pack;", c)
        store = old.index("        device half * y =", old.index(fold.GLU))
        original = new.replace(fold.STORE, old[store:old.index("\n", store)])
        self.assertEqual(original.replace(fold.BASE, old[a:b]).replace(fold.LOAD, old[c:e]), old)


if __name__ == "__main__":
    unittest.main()
