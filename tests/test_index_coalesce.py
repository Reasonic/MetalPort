from hashlib import sha256
import os
from pathlib import Path
import unittest

from validation.gguf import build_index_coalesce as trial


class IndexCoalesce(unittest.TestCase):
    def test_compaction(self):
        for n in (1, 31, 33, 255, 257, 2044, 2048, 16384, 32768, 65535):
            for words in ((0xfc00,), (0x8000,), (0x7fff, 0, 0x7c00, 0x8001, 0xbc00, 0x7bff)):
                mask = [words[i % len(words)] for i in range(n)]
                stride = (n+255)//256*32
                live = [int(x & 0x7c00 != 0x7c00) for x in mask]
                ref = [i | (x << 16) for i, x in enumerate(mask) if live[i]]
                totals = [sum(live[i*stride:(i+1)*stride]) for i in range(8)]
                for cap in (1, 513, n):
                    padded = (cap+31)//32*32
                    out = [-1]*padded
                    for i in range(8):
                        prefix = sum(totals[:i])
                        stop = min(prefix+totals[i], cap)
                        for b in range(i*stride, min((i+1)*stride, n), 32):
                            if prefix >= stop:
                                break
                            for col in range(b, min(b+32, n)):
                                dst = prefix + sum(live[b:col])
                                if live[col] and dst < stop:
                                    self.assertEqual(out[dst], -1)
                                    out[dst] = col | (mask[col] << 16)
                            prefix += sum(live[b:b+32])
                    self.assertEqual(out, ref[:cap]+[-1]*(padded-min(len(ref), cap)))

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned(self):
        raw = {}
        for name, expected in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        src = trial.patch_sources(raw, "indexCoalesce")
        self.assertEqual(src[trial.AUX].count(trial.STRIPES), 1)
        src[trial.AUX] = src[trial.AUX].replace(trial.STRIPES, "")
        self.assertEqual(src, trial.build_proof.patch_sources(raw, "control"))
