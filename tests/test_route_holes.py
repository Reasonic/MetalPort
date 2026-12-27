from pathlib import Path
import hashlib
import os
import unittest
from validation.gguf import build_route_holes as m


class RouteHoles(unittest.TestCase):
    def test_all_slots(self):
        for slots, tokens in ((1, 257), (7, 260), (8, 2044), (32, 257)):
            for period in (1, 13, 1000000):
                seen = []
                for i in range((slots*tokens + 31)//32*32):
                    t, s = divmod(i, slots)
                    if t < tokens and i % period == 0:
                        seen.append((t, s))
                self.assertEqual(seen, [(t,s) for t in range(tokens) for s in range(slots)
                                        if (t*slots+s) % period == 0])

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned(self):
        raw = {}
        for name, sha in m.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), sha)
            raw[name] = data.decode()
        a, b = [m.patch_sources(raw, mode) for mode in m.MODES]
        self.assertEqual({k for k in a if a[k] != b[k]}, {m.FILE, m.HOST})
        self.assertEqual(b[m.FILE].replace(m.CHECK, ""), a[m.FILE])
        self.assertEqual(b[m.HOST].count("kernel_mp_route_holes"), 1)
