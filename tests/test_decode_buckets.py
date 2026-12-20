"""Cache benchmark policy checks without GPU or checkpoint downloads."""

import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch


class PrefixReportTests(unittest.TestCase):
    def test_uncached_disagreements_must_stay_visible(self):
        from benchmarks.field.verify_prefix import ROOT, audit

        reports = json.loads((ROOT / "prefix.json").read_bytes())
        result = audit(reports)
        self.assertEqual(result["exact_512"], 57456)
        self.assertEqual(len(result["uncached_misses"]), 6)
        row = next(r for panel in reports for r in panel["rows"] if not r["passed"])
        row["passed"] = True
        with self.assertRaises(AssertionError):
            audit(reports)

    def test_paired_runs_require_matching_references(self):
        from benchmarks.field.verify_prefix import ROOT, audit

        reports = json.loads((ROOT / "controls.json").read_bytes())
        result = audit(reports, controls=True)
        self.assertEqual(result["choices"], 8384)
        self.assertEqual(len(result["uncached_misses"]), 18)
        run = reports[0]["rows"][0]["runs"][0]
        run["eager_oracle_error"] += 1e-9
        with self.assertRaises(AssertionError):
            audit(reports, controls=True)
        run["oracle_error"] = run["eager_oracle_error"]
        with self.assertRaises(AssertionError):
            audit(reports, controls=True)


@unittest.skipUnless(importlib.util.find_spec("transformers"), "requires Transformers")
class PrefixWidths(unittest.TestCase):
    def test_exact_cache_requires_finite_values(self):
        from benchmarks.field import cache_decode as decoder

        x = torch.arange(30, dtype=torch.float32).view(5, 6).T
        with patch.object(decoder, "compare", side_effect=AssertionError):
            self.assertEqual(decoder.compare_cache(x, x.clone()), (0.0, True))
        y = x.clone()
        y[-1, -1] += 0.125
        self.assertEqual(decoder.compare_cache(x, y), (decoder.compare(x, y), False))
        for value in (torch.inf, -torch.inf, torch.nan):
            y[0, 0] = value
            with self.assertRaises(AssertionError):
                decoder.compare_cache(y, y.clone())
            with self.assertRaises(AssertionError):
                decoder.compare_cache(y, x)

    def test_boundaries_and_prompt(self):
        from benchmarks.field.cache_decode import key_width

        for cap in (8, 17, 127, 249, 640):
            for bucket in (1, 2, 7, 64, 125):
                for stop in range(2, cap + 1):
                    self.assertEqual(key_width(cap, 0, stop, bucket), stop)
                    width = key_width(cap, stop - 1, 1, bucket)
                    self.assertLessEqual(stop, width)
                    self.assertLessEqual(width, min(stop + bucket - 1, cap))
                    self.assertTrue(width == cap or width % bucket == 0)
        with self.assertRaises(ValueError):
            key_width(20, 1, 1, 0)

    def test_padding_is_invisible(self):
        from benchmarks.field.cache_decode import causal_mask, key_width

        for stop in (2, 63, 64, 65, 128, 129, 130):
            width = key_width(130, stop - 1, 1, 64)
            values = torch.arange(width, dtype=torch.float64)
            scores = torch.sin(values)
            ref = scores[:stop].softmax(-1) @ values[:stop]
            values[stop:] = 1e9
            mask = causal_mask(torch.tensor([stop - 1]), 1, width, values.dtype)
            actual = scores + mask.flatten()
            torch.testing.assert_close(actual.softmax(-1) @ values, ref)

    def test_multi_token_offsets_and_padding(self):
        from benchmarks.field.cache_decode import causal_mask

        for start in (0, 1, 11):
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                indices = torch.arange(start, start + 5)
                mask = causal_mask(indices, 3, 17, dtype)
                self.assertEqual(mask.shape, (3, 1, 5, 17))
                self.assertEqual(mask.dtype, dtype)
                for i, position in enumerate(indices.tolist()):
                    self.assertTrue((mask[:, :, i, : position + 1] == 0).all())
                    self.assertTrue(torch.isneginf(mask[:, :, i, position + 1 :]).all())

    def test_auto_leaves_backend_to_transformers(self):
        from benchmarks.field import cache_decode

        with patch.object(
            cache_decode.tr.AutoModelForCausalLM, "from_pretrained"
        ) as factory:
            for impl in ("auto", "eager", "sdpa"):
                cache_decode.load(Path("."), "test", torch.float32, impl, {"test": {}})
                kwargs = factory.call_args.kwargs
                if impl == "auto":
                    self.assertNotIn("attn_implementation", kwargs)
                else:
                    self.assertEqual(kwargs["attn_implementation"], impl)
                self.assertTrue(kwargs["local_files_only"])
                self.assertFalse(kwargs["trust_remote_code"])
