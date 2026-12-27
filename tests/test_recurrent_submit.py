from hashlib import sha256
import os
from pathlib import Path
import unittest

from validation.gguf import build_recurrent_submit as combo
from validation.gguf import build_impact, build_projection_submit, build_delta_broadcast, build_long_gate


class ComboTest(unittest.TestCase):
    def test_unknown(self):
        with self.assertRaises(ValueError):
            combo.patch_sources({}, "other")

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned sources")
    def test_two_independent_changes(self):
        raw = {}
        for file, expected in combo.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / file).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[file] = data.decode()
        recurrent = combo.patch_sources(raw, "control")
        for name, launch in (
            ("gateLaunch", build_projection_submit.patch_sources(raw, "np2launch")),
            ("gateEarly", build_impact.patch_sources(raw, "np2earlycommit")),
        ):
            both = combo.patch_sources(raw, name)
            self.assertEqual({k for k in both if both[k] != recurrent[k]},
                             {build_projection_submit.CONTEXT})
            self.assertEqual({k for k in both if both[k] != launch[k]},
                             {build_delta_broadcast.DELTA})
            self.assertEqual(both, build_delta_broadcast.apply(launch, "pipelinedgate"))
        direct = build_long_gate.patch_sources(raw, "control")
        large = build_long_gate.patch_sources(raw, "longGateLaunch")
        delta = build_delta_broadcast.DELTA
        self.assertEqual({k for k in large if large[k]!=direct[k]}, {delta})
        self.assertEqual(large[delta].count("if (args.ne22 >= 1024)"), 1)
        loop = direct[delta].split("        for (int t = 0; t < args.ne22; ++t) {", 1)[1]
        tail = "        if (FC_gated_delta_net_rep && args.keep)"
        original = loop.split(tail, 1)[0]
        self.assertIn(original, large[delta])
        self.assertEqual(large[delta].split(tail,1)[1], direct[delta].split(tail,1)[1])
        self.assertEqual(large[delta].count("{"),large[delta].count("}"))
