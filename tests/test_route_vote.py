from hashlib import sha256
import os
from pathlib import Path
import unittest

from validation.gguf import build_route_vote as trial


class RouteVote(unittest.TestCase):
    def test_masks(self):
        for ids in ([0]*32, [-1]*32, list(range(32)), [1, -1, 2, 1, 0, 3, 2, -1]*4):
            for expert in ids:
                vote = int("".join("1" if x == expert else "0" for x in reversed(ids)), 2)
                self.assertEqual(vote, sum(1 << i for i, x in enumerate(ids) if x == expert))
                self.assertLess(vote, 2**32)

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_scope(self):
        raw = {}
        for name, expected in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        src = trial.patch_sources(raw, "routeVote")
        self.assertEqual(src[trial.MV].count(trial.VOTE), 2)
        src[trial.MV] = src[trial.MV].replace(trial.VOTE, trial.OLD)
        self.assertEqual(src, trial.build_proof.patch_sources(raw, "control"))
