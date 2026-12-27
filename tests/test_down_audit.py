from hashlib import sha256
import os
from pathlib import Path
import unittest

from validation.gguf import build_down_audit as audit


class DownAuditTest(unittest.TestCase):
    def test_summary(self):
        lines = ["MPPHASE 1 2 3 4", "MPTRACE unrelated"]
        lines += ["MPTRACE DOWN compact 2048 8 2048"] * 2
        lines += ["MPTRACE DOWN reduced 2048 8 2048", "MPTRACE DOWN single 2048 8 2048"]
        self.assertEqual(audit.summary(lines), [
            {"shape": [2048, 8, 2048], "compact": 2, "reduced": 1, "single": 1}
        ])
        for line in ("", "bad 2 8 1000", "compact 0 8 1000", "compact 2048 8 4",
                     "single 2048 8 2048", "compact 2048 8 2048 extra"):
            with self.assertRaises(ValueError):
                audit.summary(["MPTRACE DOWN " + line])

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044 sources")
    def test_host_only(self):
        raw = {}
        for file, expected in audit.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / file).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[file] = data.decode()
        base = audit.patch_sources(raw, "control")
        self.assertEqual(base, audit.build_long_gate.patch_sources(raw, "longGateLaunch"))
        trial = audit.patch_sources(raw, "auditDown")
        for code in (audit.CHECK, audit.CONSUMER, audit.COMPACT):
            self.assertEqual(trial[audit.HOST].count(code), 1)
            for field in ("->name", "->data", "ggml_metal_encoder_"):
                self.assertNotIn(field, code)
            trial[audit.HOST] = trial[audit.HOST].replace(code, "")
        self.assertEqual(base, trial)
