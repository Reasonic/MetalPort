"""Offline tests for rejecting incomparable packed projection measurements."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from validation.fp8_reuse.verify import verify


class ReuseEvidence(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.mac = Path(tmp.name) / "mac"
        self.cuda = Path(tmp.name) / "cuda"
        self.rows = []
        arrays = {}
        for n in (1, 2, 3, 4, 5, 7, 8, 16, 32):
            for kind in ("dense", "expert"):
                y = np.full((n, 3), 0.25, dtype=np.float32)
                arrays[f"{kind}_{n}"] = y
                self.rows.append(
                    dict(
                        kind=kind,
                        tokens=n,
                        x="f" * 64,
                        output=hashlib.sha256(y.tobytes()).hexdigest(),
                        times_ms=dict(control=[2.0] * 12, reuse=[1.0] * 12),
                    )
                )
        for prefix in (self.mac, self.cuda):
            np.savez(prefix, **arrays)
        self.write(self.mac)
        self.write(self.cuda)

    def write(self, prefix, **overrides):
        data = dict(
            device="mps" if prefix == self.mac else "cuda",
            model="test",
            torch="local",
            revision="pinned",
            layer=3,
            expert=0,
            fixture="a" * 64,
            rows=self.rows,
            rounds=12,
        )
        data.update(overrides)
        prefix.with_suffix(".json").write_text(json.dumps(data))

    def test_paired(self):
        data = verify(self.mac, self.cuda)
        self.assertTrue(
            all(r["wins"] == 12 and r["speedup"] == 2 for r in data["rows"])
        )

    def test_mismatched_inputs_or_checkpoint(self):
        self.write(self.cuda, fixture="b" * 64)
        with self.assertRaisesRegex(ValueError, "Different fixture"):
            verify(self.mac, self.cuda)
        self.rows[-1]["x"] = "a" * 64
        self.write(self.cuda)
        with self.assertRaisesRegex(ValueError, "Different x"):
            verify(self.mac, self.cuda)

    def test_incomplete_or_corrupted(self):
        self.write(self.mac, rows=self.rows[:-1])
        with self.assertRaisesRegex(ValueError, "Missing workload"):
            verify(self.mac, self.cuda)
        self.rows[-1]["times_ms"]["reuse"].pop()
        self.write(self.mac)
        with self.assertRaisesRegex(ValueError, "Incomplete timing"):
            verify(self.mac, self.cuda)
        self.rows[0]["output"] = "e" * 64
        self.write(self.mac)
        with self.assertRaisesRegex(ValueError, "Output digest"):
            verify(self.mac, self.cuda)
