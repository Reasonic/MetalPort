"""Verify the actual combined source and the named comparison baseline."""
from hashlib import sha256
import os
from pathlib import Path
import unittest

from validation.gguf import build_compact_replay as proof


class CompactReplayTest(unittest.TestCase):
    def test_dispatch_coverage(self):
        prepared = "MPTRACE PREPARED 1 2048 8 2048"
        fallback = "MPTRACE PREPARED 0 2048 8 2048"
        full = "MPTRACE REPLAYFOLD 8192 4 7"
        short = "MPTRACE REPLAYFOLD 8192 2 0"
        lines = iter(["noise", prepared, fallback, full, short, full, "MPTRACE REPLAYFOLD 8192 4 3"])
        report = proof.coverage(lines, verify_tokens=4)
        self.assertEqual(report["verification_hits"], 3)
        self.assertEqual(report["experts"][0]["fallback"], 1)
        self.assertEqual([r["history"] for r in report["replay"]], [0, 3, 7])
        self.assertEqual([r["dispatches"] for r in report["replay"]], [1, 1, 2])
        for sample in ([prepared], [full], [fallback, full], [prepared, short],
                       [prepared, full, "MPTRACE REPLAYFOLD 8192 4 6"]):
            with self.assertRaises(ValueError):
                proof.coverage(sample, verify_tokens=4)

    def test_reject_unknown(self):
        with self.assertRaises(ValueError):
            proof.patch_sources({}, "replayFold")

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044 source")
    def test_sources(self):
        root = Path(os.environ["MP_TEST_METAL_SRC"])
        raw = {}
        for name, expected in proof.HASHES.items():
            data = (root / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), expected)
            raw[name] = data.decode()
        host = proof.HOST
        control = proof.patch_sources(raw, "control")
        self.assertEqual(control, proof.compact.patch_sources(raw, "proofCompactInput"))
        base = proof.replay.patch_sources(raw, "control")
        self.assertEqual(base, proof.compact.patch_sources(raw, "control"))
        folded = proof.replay.patch_sources(raw, "replayFold")
        src = proof.patch_sources(raw, "compactReplay")
        self.assertEqual(src[proof.compact.MATMUL], control[proof.compact.MATMUL])
        for k in (proof.replay.SSM, proof.replay.TABLE, proof.replay.HEADER):
            self.assertEqual(src[k], folded[k])
        self.assertEqual(src[host].replace(proof.replay.ENCODE, ""), control[host])
        self.assertEqual(src[host].count(proof.compact.STAGE), 1)
        self.assertEqual(src[host].count(proof.replay.ENCODE), 1)
        traced = proof.patch_sources(raw, "compactReplayAudit")
        for label in ("MPTRACE PREPARED ", "MPTRACE REPLAYFOLD "):
            self.assertNotIn(label, src[host])
            self.assertEqual(traced[host].count(label), 1)
        self.assertEqual({k for k in src if src[k] != traced[k]}, {host})
        with self.assertRaisesRegex(ValueError, "escaped"):
            proof.compose(base, control, {**folded, host: folded[host] + "\n// escaped"})
        overlap = control[host].replace("int ggml_metal_op_cpy(", "int ggml_metal_op_cpy( ")
        with self.assertRaisesRegex(ValueError, "also changed"):
            proof.compose(base, {**control, host: overlap}, folded)
