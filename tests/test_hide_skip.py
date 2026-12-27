from hashlib import sha256
import os
from pathlib import Path
import unittest
from validation.gguf import build_hide_skip as trial


class Fetch(unittest.TestCase):
    def test_edges(self):
        for count in [1, 63, 64, 65, 2044, 2048]:
            start = (count-1)//64*64
            coords = [(start+i*8+lane//16, lane%16) for i in range(8) for lane in range(128)
                      if start+i*8+lane//16 < count]
            self.assertEqual(coords, [(t,x) for t in range(start, count) for x in range(16)])

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_activation(self):
        raw = {}
        for name, expected in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        src = trial.patch_sources(raw, "hideSkip")[trial.MATMUL]
        start = src.index("kernel void kernel_mp_gated_projection(")
        body = src[start:src.index("\n}", start)]
        self.assertEqual(body.count("if (t < count)"), 3)
        self.assertLess(body.index("hidden[offset]"), body.index("mm.run("))
        self.assertEqual(body.count("fma(skip_tile[i], prob, mixed[i])"), 1)
