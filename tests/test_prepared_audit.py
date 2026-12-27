from hashlib import sha256
import os
from pathlib import Path
import unittest

from validation.gguf import build_prepared_audit as audit


class PreparedAuditTest(unittest.TestCase):
    def test_diagnostics(self):
        lines = ["MPPHASE sample", audit.PREFIX + "0 2048 8 2044"]
        lines += [audit.PREFIX + "1 2048 8 2048"] * 2
        self.assertEqual(audit.summary(lines), [
            {"shape": [2048, 8, 2044], "prepared": 0, "fallback": 1},
            {"shape": [2048, 8, 2048], "prepared": 2, "fallback": 0},
        ])
        for bad in ("", "2 2048 8 2048", "1 0 8 2048", "1 2048 8 4", "1 2048 8 2048 1"):
            with self.assertRaises(ValueError):
                audit.summary([audit.PREFIX + bad])
        with self.assertRaises(ValueError):
            audit.summary(["MPPHASE sample"])

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_dispatch_location(self):
        raw = {}
        for name, expected in audit.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        src = audit.patch_sources(raw, "auditPrepared")
        host = src[audit.HOST]
        before, after = host.split(audit.LOG)
        self.assertIn("ggml_metal_encoder_dispatch_threadgroups(enc, max_tiles", before.splitlines()[-1])
        self.assertTrue(after.startswith(audit.MARKER))
        src[audit.HOST] = before + after
        self.assertEqual(src, audit.candidate.patch_sources(raw, "proofCompactInput"))
