"""Offline benchmark checks. No model, local server or GPU is needed."""
import hashlib
import json
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np

BENCH = Path(__file__).resolve().parents[1] / "benchmarks" / "h3"


class H3BenchmarkTests(unittest.TestCase):
    def test_all_reference_laps(self):
        parse = runpy.run_path(str(BENCH / "run.py"))["reference_timings"]
        stats = parse("""prompt -> 43 tokens (100 ms)
text encoded (43 rows, 0 vision), encoder resident 14.23 GB, released (200 ms load+encode)
dit loaded in 300 ms, text refined in 400 ms
step 1/1 sigma 1.0000 (500 ms)
sampling done in 600 ms, DiT released
video decoded in 700 ms (load+decode)
audio decoded: 165600 samples/ch at 32000 Hz (800 ms)""")
        self.assertEqual(stats.pop("steps_s"), [.5])
        self.assertEqual(stats, dict(tokenize_s=.1, text_s=.2, load_dit_s=.3, refine_s=.4,
                                     sampling_s=.6, video_s=.7, audio_s=.8))

    def test_comparison_and_mismatch(self):
        compare = runpy.run_path(str(BENCH / "compare.py"))["compare"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("mlx-serve", "metalport"):
                p = root / name
                stats = dict(backend=name, request=dict(steps=4, num_frames=1, height=1, width=1, seed=42),
                             peak_rss_bytes=0, steps_s=[1]*4, text_s=1, sampling_s=4, video_s=2, audio_s=1,
                             samples_per_channel=2, joint_attention_calls=200)
                if name == "mlx-serve":
                    stats.update(tokenize_s=.1, load_dit_s=.6, refine_s=.3)
                for fmt, data in (("rgb", bytes([1, 2, 3])), ("pcm", np.zeros((2, 2), "<i2").tobytes())):
                    p.with_suffix("." + fmt).write_bytes(data)
                    stats[fmt + "_sha256"] = hashlib.sha256(data).hexdigest()
                p.with_suffix(".json").write_text(json.dumps(stats))
            result = compare(root)
            self.assertTrue(result["rgb_identical"] and result["pcm_identical"])
            self.assertAlmostEqual(result["pipeline_s_ratio_serve_over_port"], 9/8)
            original = root / "original"
            original.mkdir()
            stats.update(device="Apple M5", mlx="0.32.5", tokens=15442)
            old = dict(stats, sampling_s=6)
            (original / "metalport.json").write_text(json.dumps(old))
            for ext in ("rgb", "pcm"):
                target = original / ("metalport." + ext)
                target.write_bytes(p.with_suffix("." + ext).read_bytes())
            p.with_suffix(".json").write_text(json.dumps(stats))
            with self.assertRaisesRegex(ValueError, "Expected original"):
                compare(root, original)
            stats.update(optimized=True)
            p.with_suffix(".json").write_text(json.dumps(stats))
            result = compare(root, original)
            self.assertEqual(result["pipeline_s_ratio_original_over_port"], 10/8)
            self.assertTrue(result["rgb_identical"] and result["pcm_identical"])
            with self.assertRaisesRegex(ValueError, "Expected previous"):
                compare(root, previous=original)
            old["optimized"] = True
            (original / "metalport.json").write_text(json.dumps(old))
            result = compare(root, previous=original)
            self.assertEqual(result["pipeline_s_ratio_previous_over_port"], 10/8)
            self.assertTrue(result["rgb_identical"] and result["pcm_identical"])
            with self.assertRaisesRegex(ValueError, "single baseline"):
                compare(root, previous=original, reference=root)
            stats["request"]["seed"] = 1
            p.with_suffix(".json").write_text(json.dumps(stats))
            with self.assertRaisesRegex(ValueError, "Requests differ"):
                compare(root)
            p.with_suffix(".rgb").write_bytes(b"abc")
            with self.assertRaisesRegex(ValueError, "checksum"):
                compare(root)


if __name__ == "__main__":
    unittest.main()
