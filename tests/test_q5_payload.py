import hashlib
import os
from pathlib import Path
import unittest

from validation.gguf import build_q5_payload as trial


class PayloadTest(unittest.TestCase):
    def test_words(self):
        for blocks in (1, 8, 16, 32):
            stride = 176 * blocks
            data = bytes((j * 113 + j // 29) % 256 for j in range(stride * 4))
            for block in range(blocks):
                for tid in range(8):
                    idx = 176 * block + (tid % 4)*8
                    q1 = idx + 48 + 32*(tid//4)
                    for base in (q1, q1+64, idx+16):
                        self.assertEqual(base % 4, 0)
                        for r in range(4):
                            p = base + r*stride
                            words = [data[p+j*4:p+j*4+4] for j in (0, 1)]
                            self.assertEqual([words[i//4][i%4] for i in range(8)], list(data[p:p+8]))

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires b13044")
    def test_pinned(self):
        raw = {}
        for key, sha in trial.HASHES.items():
            buf = (Path(os.environ["MP_TEST_METAL_SRC"])/key).read_bytes()
            self.assertEqual(hashlib.sha256(buf).hexdigest(), sha)
            raw[key] = buf.decode()
        ref = trial.patch_sources(raw, "control")
        cand = trial.patch_sources(raw, "q5Payload")
        self.assertEqual([k for k in ref if ref[k] != cand[k]], [trial.MV])
        shader = cand[trial.MV]
        self.assertLess(shader.index(trial.LOAD), shader.index("device const float * y2", shader.index(trial.LOAD)))
        for key, cnt in (("low", 2), ("upper", 2), ("high", 1)):
            self.assertEqual(shader.count(key+"[row][l/4][l%4]"), cnt)
        self.assertEqual(shader.split(trial.LOAD)[1].split("dh += args.nb01/2;",1)[1],
                         ref[trial.MV].split("void kernel_mul_mv_q5_K_f32_impl(")[1].split("dh += args.nb01/2;",1)[1])
