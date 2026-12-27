"""Invariants for prompt staging, dispatch and paired model measurements."""

from collections import Counter
import json
from pathlib import Path
from statistics import median
from unittest import TestCase

from validation.gguf import (
    build_projection_fan as fan,
    build_projection_reuse as reuse,
    build_projection_stage as stage,
    build_projection_stream as stream,
)
from validation.gguf.build_engine import VERIFICATION
from validation.gguf.compare_joint import check_pair, METAL
from validation.gguf.projection_checks import PANELS, check_projection_dispatch


class PanelLayout(TestCase):
    def test_segment_permutation(self):
        # The 64-wide panels are a permutation of 16-value input segments.
        # Each pair of consecutive segments uses exactly one coefficient pair.
        for k, m in ((512, 257), (1280, 388), (2048, 1024)):
            stride = k // 16
            indices = set()
            previous = -1
            for i in range(m * stride):
                row, seg = divmod(i, stride)
                dest = (seg // 4 * m + row) * 4 + seg % 4
                self.assertEqual(dest % 2, i % 2)
                if i % 2:
                    self.assertEqual(dest, previous + 1)
                previous = dest
                indices.add(dest)
            self.assertEqual(indices, set(range(m * stride)))
            self.assertEqual(
                len(indices) * 16 + len(indices) // 2 * 8, k * m // 32 * 40
            )

    def test_four_readers(self):
        for striped in (False, True):
            panel = Counter()
            for i in range(256):
                row, reader = (i % 64, i // 64) if striped else divmod(i, 4)
                for half in (0, 32):
                    for offset in range(8):
                        panel[row, half + 8 * reader + offset] += 1
            self.assertEqual(
                panel, Counter((r, c) for r in range(64) for c in range(64))
            )

    def test_shared_memory(self):
        for rows, cols, depth, copies in stream.LAYOUTS.values():
            self.assertEqual(cols % 32, 0)
            self.assertEqual(128 % depth, 0)
            self.assertLessEqual(rows * depth * copies * 2, 32768)
            self.assertIn(copies, (1, 2))
            seen = Counter()
            for lane in range(rows * 2):
                for block in range(depth // 32):
                    for offset in range(16):
                        seen[lane // 2, block * 32 + lane % 2 * 16 + offset] += 1
            self.assertEqual(
                seen, Counter((r, k) for r in range(rows) for k in range(depth))
            )

    def test_dispatch_requires_all_expected_calls(self):
        log = "".join(
            f"MP_STREAM8 {k} {m} {n} 16384\n" * 81 for k, m, n in PANELS.values()
        )
        check_projection_dispatch("panels", "select8", log)
        for bad in (
            log.split("\n", 1)[1],
            log + "MP_STREAM8 8192 260 2044 16384\n",
            log.replace("16384", "8192"),
        ):
            with self.assertRaises(ValueError):
                check_projection_dispatch("panels", "select8", bad)
        with self.assertRaises(ValueError):
            check_projection_dispatch("panels", "control", log)
        for mod in (fan, stage, stream):
            raw = {}
            self.assertIs(mod.apply(raw, "control"), raw)
            with self.assertRaises(ValueError):
                mod.apply({}, "unknown")
        self.assertIn("q8-narrow", VERIFICATION)
        self.assertTrue(set(reuse.MODES).isdisjoint(VERIFICATION))


class PanelEvidence(TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "evidence/engine"
        cls.data = json.loads((root / "dense-panels.json").read_text())
        cls.prior = json.loads((root / "components.json").read_text())

    def test_tensor_screens(self):
        screens = self.data["screens"]
        suites = {
            "stage": stage.MODES,
            "stage-local": stage.LOCAL,
            "stage-codes": stage.CODES,
            "stage-slab": stage.SLABS,
            "q5-fan": fan.MODES,
            "reuse8": reuse.MODES,
            "stream8": stream.MODES,
            "stream-depth": stream.DEPTHS,
            "slender": ("control", "stream64", "stream2"),
            "panels": ("control", "select8"),
        }
        self.assertEqual(set(screens), set(suites))
        for key, modes in suites.items():
            screen = screens[key]
            self.assertEqual(screen["failures"], {})
            self.assertEqual(set(screen["metal_sha256"]), set(modes))
            for mode in modes:
                rows = screen["samples_ms"][mode]
                self.assertEqual(len(rows), screen["rounds"])
                self.assertGreaterEqual(len(rows), 2)
                for row in rows:
                    self.assertEqual(set(row), set(screen["outputs"]))
                    self.assertGreater(min(row.values()), 0)
                for name, t in screen["median_ms"][mode].items():
                    self.assertAlmostEqual(t, median(row[name] for row in rows))
        for suite in ("stage-local", "stage-codes", "stage-slab", "reuse8"):
            self.assertEqual(screens[suite]["outputs"], screens["stage"]["outputs"])
        self.assertEqual(
            screens["stream8"]["outputs"], screens["stream-depth"]["outputs"]
        )
        self.assertEqual(
            screens["q5-fan"]["outputs"], self.prior["screens"]["q5-edges"]["outputs"]
        )

    def test_model_runs(self):
        self.assertEqual(self.data["model_sha256"], self.prior["model_sha256"])
        self.assertEqual(
            [(r["stats"]["prompt_n"], r["mode"]) for r in self.data["long"]],
            [
                (16384, "control"),
                (16384, "select8"),
                (32768, "select8"),
                (32768, "control"),
            ],
        )
        for row in self.data["long"]:
            before = next(
                r
                for r in self.prior["long"]
                if r["mode"] == "control"
                and r["stats"]["prompt_n"] == row["stats"]["prompt_n"]
            )
            check_pair(before, row)
            expected = before["manifest"].copy()
            expected[METAL] = self.data["screens"]["panels"]["metal_sha256"][
                row["mode"]
            ]
            self.assertEqual(row["manifest"], expected)
        dispatch = self.data["dispatch"]
        for key in ("scores_sha256", "tokens_sha256"):
            self.assertEqual(dispatch["control"][key], dispatch["select8"][key])
        counts = dispatch["select8"]["counts"].copy()
        self.assertEqual(counts.pop("MP_STREAM8 8192 260 2048 16384"), 80)
        self.assertEqual(counts, dispatch["control"]["counts"])
        self.assertEqual(set(self.data["transfer"]), set(self.prior["transfer"]))
        for model, rows in self.data["transfer"].items():
            self.assertEqual(set(rows), {"multilingual", "code", "structured"})
            for case, row in rows.items():
                self.assertEqual(set(row["checks"]), {"direct", "lookup", "mtp"})
                for key in ("input_sha256", "output_sha256", "scores_sha256"):
                    self.assertEqual(
                        row[key], self.prior["transfer"][model]["tiled"][case][key]
                    )
