from hashlib import sha256
import os
from pathlib import Path
import unittest

from validation.gguf import build_sparse_merge_tail as trial


class SparseMergeTail(unittest.TestCase):
    def test_slot_and_tree(self):
        def tree(wide):
            lanes = {(g, h): (g, h) for g in range(4) for h in range(8)}
            barriers = 0
            for r in (2, 1):
                width = 8 if wide and r == 1 else 4
                for offset in range(0, 8, width):
                    slots = [None]*8
                    for g in range(r, 2*r):
                        for u in range(width):
                            index = (g-r)*width+u
                            self.assertIsNone(slots[index])
                            slots[index] = lanes[g, offset+u]
                    barriers += 1
                    for g in range(r):
                        for u in range(width):
                            key = g, offset+u
                            lanes[key] = lanes[key], slots[g*width+u]
                    barriers += int(width == 4)
            return [lanes[0, h] for h in range(8)], barriers
        ref, before = tree(False)
        got, after = tree(True)
        self.assertEqual(ref, got)
        self.assertEqual((before, after), (8, 5))

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned(self):
        raw = {}
        for name, expected in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        src = trial.patch_sources(raw, "sparseMergeTail")
        parent = trial.patch_sources(raw, "control")
        self.assertEqual([k for k in parent if src[k] != parent[k]], [trial.VEC])
        shader = src[trial.VEC]
        start = shader.index("if (NSG == 4) {", shader.index("// Reuse the same slots"))
        end = shader.index("                } else {", start)
        body = shader[start:end]
        self.assertEqual(body.count(trial.BARRIER), 3)
        self.assertEqual(body.count("*8 + u"), 2)
        self.assertEqual(body.count("u < 8"), 2)
        self.assertEqual(shader.count("{") - shader.count("}"),
                         parent[trial.VEC].count("{") - parent[trial.VEC].count("}"))
        self.assertIn("nsg*4*(2 + dv_pad)*sizeof(float)/2", src["ggml-metal-ops.cpp"])
