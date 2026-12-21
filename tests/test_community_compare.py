import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.community import compare


class ComparisonTests(unittest.TestCase):
    def test_gqa_selection_references(self):
        root = compare.EVIDENCE / "community/selection"
        reports = [compare.read(root / name) for name in (
            "m5.json", "m5-2.14.0.json", "m5-2.15.0.json"
        )]
        self.assertEqual(len({r["software"]["runtime_sha256"] for r in reports}), 1)
        for r, version in zip(reports, ("2.9.1", "2.14.0", "2.15.0"), strict=True):
            self.assertEqual(r["software"]["torch"], version)
            self.assertTrue(all("same time" in row for row in compare.quick(r)))
            trials = [t for t in r["kernel_choices"] if t["family"] == "gqa_backend"]
            self.assertEqual(len(trials), 0 if version == "2.9.1" else 3)
            for trial, row in zip(trials, r["decode"]):
                self.assertEqual(trial["selected"], row["metalport_backend"])

    def test_previous_m5_references(self):
        root = compare.EVIDENCE / "field/gaps"
        full = compare.read(root / "m5.json")
        quick = compare.read(root / "m5-2.14.0.json")
        self.assertEqual(full["software"]["runtime_sha256"], quick["software"]["runtime_sha256"])
        for report, version, count in ((full, "2.9.1", 14), (quick, "2.14.0", 12)):
            self.assertEqual(report["software"]["torch"], version)
            rows = compare.quick(report)
            self.assertEqual(len(rows), count)
            self.assertTrue(all("same time" in row for row in rows))
            minimal = dict(report)
            minimal.pop("fastwan", None)
            minimal.pop("decode")
            self.assertEqual(len(compare.quick(minimal)), 6)
        self.assertIn("FastWan skipped", compare.quick(dict(quick, fastwan=full["fastwan"]))[-1])
        quick["software"]["torch"] = "unknown"
        with self.assertRaisesRegex(ValueError, "PyTorch version"):
            compare.quick(quick)

    def test_reference_results(self):
        sample = compare.read(compare.EVIDENCE / "community/m5.json")
        rows = compare.quick(sample)
        self.assertEqual(len(rows), 8)
        self.assertTrue(all("same time" in row for row in rows))
        self.assertIn("20.0% less time", compare.row("sample", "ms", 80, 100))
        self.assertIn("20.0% more time", compare.row("sample", "ms", 120, 100))

    def test_reject_mismatched_inputs(self):
        sample = compare.read(compare.EVIDENCE / "community/m5.json")
        sample["fastwan"]["fused_rotary"] = not sample["fastwan"]["fused_rotary"]
        rows = compare.quick(sample)
        self.assertEqual(len(rows), 7)
        self.assertIn("FastWan skipped", rows[-1])
        with self.assertRaises(ValueError):
            compare.quick(dict(sample, seed=0))
        with self.assertRaises(ValueError):
            compare.quick(dict(sample, hardware={"device": "cpu"}))
        sample["cases"][0]["timings"]["metalport"]["median_ms"] = 0
        with self.assertRaises(ValueError):
            compare.quick(sample)

    def test_updated_adapter_reference(self):
        reference = compare.read(compare.EVIDENCE / "ptx/full-community.json")
        self.assertEqual(len(compare.quick(reference)), 14)
        current = compare.read(compare.EVIDENCE / "ptx/community.json")
        self.assertEqual(len(compare.quick(current)), 14)
        latest = compare.read(compare.EVIDENCE / "field/recheck.json")
        self.assertEqual(len(compare.quick(latest)), 14)
        for folder in ("round125", "round126", "round127", "round128", "round129", "round130", "round131", "round132", "round133", "round134", "round135", "round136", "round137", "round138", "round139", "round144", "round174", "round204", "frontier", "nextB", "restore", "field"):
            report = compare.read(compare.EVIDENCE / folder / "m5.json")
            self.assertEqual(len(compare.quick(report)), 14)
            self.assertTrue(all("same time" in row for row in compare.quick(report)))

    def test_tiled_policy_mismatch(self):
        report = compare.read(compare.EVIDENCE / "round127/m5.json")
        with self.assertRaisesRegex(ValueError, "Tiled attention settings differ"):
            compare.quick(dict(report, tiled_attention="1"))

    def test_grouped_attention_report(self):
        sample = compare.read(compare.EVIDENCE / "round124/m5.json")
        self.assertEqual(len(compare.quick(sample)), 14)
        sample.pop("fastwan")
        self.assertEqual(len(compare.quick(sample)), 12)
        sample["decode"][0]["timings"]["native"]["relative_l2"] = 0.01
        with self.assertRaises(ValueError):
            compare.quick(sample)
        sample.pop("decode")
        self.assertEqual(len(compare.quick(sample)), 6)
        sample["software"]["runtime_sha256"] = "unknown"
        with self.assertRaises(ValueError):
            compare.quick(sample)

    def test_decode(self):
        sample = compare.read(compare.EVIDENCE / "round117/results.json")["results"]["qwen-source"]
        self.assertTrue(all("same time" in row for row in compare.qwen(sample)))
        next(v for v in sample["stats"] if v["path"] == "dense")["tokens"] = []
        with self.assertRaises(ValueError):
            compare.qwen(sample)

    def test_video(self):
        sample = compare.read(compare.EVIDENCE / "round89/results.json")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "encode.json").write_text(json.dumps(sample["encode"]))
            for mode in ("native", "dynamic"):
                file = root / f"224x384x17x20-89-{mode}.json"
                file.write_text(json.dumps(sample[mode]))
            self.assertTrue(all("same time" in row for row in compare.hunyuan(root)))
            sample["dynamic"]["rows"][0]["sha256"] = "0" * 64
            file.write_text(json.dumps(sample["dynamic"]))
            with self.assertRaises(ValueError):
                compare.hunyuan(root)
