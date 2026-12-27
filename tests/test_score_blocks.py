"""Host-only tests. Do not load a model or open a GPU device."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from validation.gguf import build_worker_schedule as builder


class ScoreBlocksTest(unittest.TestCase):
    def test_only_selector(self):
        original, plugin = builder.sources("control")
        trial, trial_plugin = builder.sources("vectorselect")
        self.assertEqual(plugin, trial_plugin)
        self.assertIn("if (digest) digest->add(logits, vocab);", trial)
        self.assertEqual(trial.count("return mp_select_scores(logits,vocab);"), 1)
        self.assertEqual(original[original.index("// An optional model plugin"):],
                         trial[trial.index("// An optional model plugin"):])
        self.assertNotIn("mp_select_scores", original)
        with self.assertRaises(ValueError):
            builder.sources("unknown")

    @unittest.skipUnless(shutil.which("clang++"), "needs clang++")
    def test_differential_probe(self):
        probe = Path(builder.__file__).with_name("bench_selector.cpp")
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "score_test"
            subprocess.run(["clang++", "-std=c++17", "-O3", "-Wno-deprecated-declarations",
                            probe, "-o", out], check=True)
            subprocess.run([out], check=True)
