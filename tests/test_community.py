import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from metalport import benchmark
from metalport.__main__ import main


class CommunityTests(unittest.TestCase):
    def test_version_follows_imported_code(self):
        with TemporaryDirectory() as tmp, patch.object(benchmark, "distribution") as lookup:
            root = Path(tmp).resolve() / "metalport"
            installed = lookup.return_value
            installed.version = "0.28.0"
            installed.locate_file.return_value = root.parent / "elsewhere" / "metalport"
            config = root.parent / "pyproject.toml"
            config.write_text('[project]\nname="metalport"\nversion="0.33.0"')
            self.assertEqual(benchmark._runtime_version(root), "0.33.0")
            lookup.assert_not_called()
            for text in ('[project]\nname="other"\nversion="1"', '[broken'):
                config.write_text(text)
                self.assertEqual(benchmark._runtime_version(root), "source")
            config.unlink()
            installed.locate_file.return_value = root
            self.assertEqual(benchmark._runtime_version(root), "0.28.0")
            lookup.side_effect = benchmark.PackageNotFoundError()
            self.assertEqual(benchmark._runtime_version(root), "source")

    def test_timer_excludes_warmup_and_waits_for_every_sample(self):
        sync = Mock()
        iterator = iter(range(26))
        ticks = [value for i in range(1, 22) for value in (0, i * 1000000)]
        with patch.object(benchmark, "perf_counter_ns", side_effect=ticks):
            value, report = benchmark.measure(lambda: next(iterator), sync)
        self.assertEqual(value, 25)
        self.assertEqual(sync.call_count, 22)
        self.assertEqual(report["median_ms"], 11)
        self.assertEqual(report["p90_ms"], 19)
        self.assertEqual(len(report["samples_ms"]), 21)

    def test_no_implicit_cpu(self):
        torch = Mock()
        torch.backends.mps.is_available.return_value = False
        torch.cuda.is_available.return_value = False
        with self.assertRaisesRegex(RuntimeError, "--device cpu"):
            benchmark.hardware(torch, "auto")

    def test_shareable_output(self):
        import torch

        with (
            TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()) as out,
            patch.dict("os.environ", {}),
        ):
            path = Path(tmp) / "report.json"
            args = ["benchmark", "--device", "cpu", "--output", str(path)]
            threads = torch.get_num_threads()
            try:
                main(args)
            finally:
                torch.set_num_threads(threads)
            saved = path.read_text()
            data = json.loads(saved)
            self.assertNotIn(str(Path.home()), saved)
            self.assertNotIn(tmp, saved)
            self.assertEqual(data["suite"], benchmark.SUITE)
            self.assertEqual(len(data["cases"]), 3)
            for row in data["cases"]:
                self.assertEqual(list(row["timings"]), ["native"])
                self.assertEqual(row["timings"]["native"]["relative_l2"], 0)
            md = path.with_suffix(".md")
            self.assertEqual(md.read_text().rstrip(), out.getvalue().rstrip())
            self.assertIn("lower is better", md.read_text())
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(args)
            self.assertEqual(path.read_text(), saved)
            path.unlink()
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(args)
            self.assertFalse(path.exists())

    def test_rejects_incorrect_outputs(self):
        import torch

        case = ("bad", lambda x: x, None, (torch.ones(8),))
        with patch.object(benchmark, "workloads", return_value=[case]):
            for output in (torch.zeros(8), torch.full((8,), float("nan")), torch.ones(2)):
                with patch.object(benchmark, "measure", return_value=(output, {})):
                    with self.assertRaises(ValueError):
                        benchmark.run_cases(torch, "cpu")

    def test_mps_routes(self):
        import torch

        if not torch.backends.mps.is_available():
            self.skipTest("Requires an Apple GPU")
        with torch.inference_mode():
            rows = benchmark.run_cases(torch, "mps")
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(set(row["timings"]), {"metalport", "native"})
            for record in row["timings"].values():
                self.assertLessEqual(record["relative_l2"], 1e-3)
                self.assertEqual(len(record["samples_ms"]), 21)

    def test_decode_benchmark(self):
        import torch

        if not torch.backends.mps.is_available():
            self.skipTest("Requires an Apple GPU")
        with torch.inference_mode():
            rows = benchmark.decode_cases(torch)
        self.assertEqual(len(rows), 3)
        for case in rows:
            self.assertIn(case["metalport_backend"], ("native", "metal"))
            self.assertEqual(set(case["timings"]), {"native", "metalport"})
            for timing in case["timings"].values():
                self.assertLessEqual(timing["relative_l2"], 0.001)
                self.assertEqual(len(timing["samples_ms"]), 21)

    def test_cache_integrity(self):
        import numpy as np
        import wan_context as cache

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for directory in ("text_encoder", "tokenizer"):
                (root / directory).mkdir()
            file = root / "tokenizer/test"
            file.write_bytes(b"data")
            key = cache.cache_key(root, "prompt", ["a"])
            self.assertNotEqual(key, cache.cache_key(root, "other", ["a"]))
            self.assertNotEqual(key, cache.cache_key(root, "prompt", ["b"]))
            file.write_bytes(b"new data")
            self.assertNotEqual(key, cache.cache_key(root, "prompt", ["a"]))
            value = np.ones(cache.SHAPE, dtype=np.float16)
            compute = Mock(return_value=value)
            self.assertFalse(cache.cached_context(root, key, compute)[1])
            reused, hit = cache.cached_context(root, key, compute)
            self.assertTrue(hit)
            np.testing.assert_array_equal(value, reused)
            compute.assert_called_once()
            path = root / (key + ".bin")
            for damaged in (b"x", b"x" * (cache.SIZE + 32)):
                path.write_bytes(damaged)
                self.assertFalse(cache.cached_context(root, key, compute)[1])
