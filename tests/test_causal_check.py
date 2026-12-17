"""Regression checks for the shared BF16 prefix in GitHub issue 2."""

import os
import sys
import unittest
from unittest.mock import patch

import torch

from benchmarks.community import causal_check, compare


def report():
    return {
        "chip": "Apple M5 Max",
        "torch": "2.9.1",
        "dtype": "torch.bfloat16",
        "explicit": False,
        "cases": [
            dict(length=n, before=0.0, after=0.0, visible=0.5) for n in (128, 1024)
        ],
    }


def source_result():
    result = compare.read(compare.EVIDENCE / "round117/results.json")["results"][
        "qwen-source"
    ]
    return dict(result, prefill_check=report())


class CausalCheck(unittest.TestCase):
    def test_detect_leak_before_model_setup(self):
        with patch.object(sys, "path", list(sys.path)):
            from validation.round117 import generate
        cases = report()["cases"]
        cases[1]["after"] = 0.25
        with (
            patch.dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="0"),
            patch.object(torch.backends.mps, "is_available", return_value=True),
            patch.object(
                torch.backends.mps, "get_name", return_value="Apple M5 Max", create=True
            ),
            patch.object(causal_check, "measure", side_effect=cases) as measure,
            patch.object(generate, "WEIGHT") as weight,
            self.assertRaisesRegex(
                ValueError, "1024 tokens.*0.0 -> 0.25.*explicit-prefill"
            ),
        ):
            generate.run("source")
        weight.open.assert_not_called()
        self.assertEqual(measure.call_count, 2)

    def test_fail_closed_on_bad_control_or_incomplete_report(self):
        for field, bad in (("before", 0.25), ("after", float("nan")), ("visible", 0.0)):
            sample = source_result()
            sample["prefill_check"]["cases"][0][field] = bad
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, "causal check failed"),
            ):
                compare.qwen(sample)
        for key, value in (("cases", []), ("explicit", 1), ("dtype", "torch.float16")):
            sample = source_result()
            sample["prefill_check"][key] = value
            with (
                self.subTest(key=key),
                self.assertRaisesRegex(ValueError, "mismatched"),
            ):
                compare.qwen(sample)

    def test_reference_check_is_independent_of_local_agreement(self):
        sample = source_result()
        for trial in sample["stats"]:
            trial["tokens"] = [13, 20, 17, 619, 760, 220, 18, 13]
        for legacy in (False, True):
            if legacy:
                del sample["prefill_check"]
            with self.assertRaisesRegex(
                ValueError, "Reference tokens differ.*causal_check.py"
            ):
                compare.qwen(sample)

    def test_local_only_keeps_all_numerical_gates(self):
        sample = source_result()
        self.assertTrue(all("same time" in r for r in compare.qwen(sample)))
        for key, value in (("torch", "2.15.0"), ("explicit", True)):
            sample = source_result()
            sample["prefill_check"][key] = value
            self.assertTrue(all("Local only" in r for r in compare.qwen(sample)))
            next(r for r in sample["stats"] if r["path"] == "masked")["repeat"] = False
            with self.assertRaisesRegex(ValueError, "numerical checks"):
                compare.qwen(sample)

    def test_fallback_must_be_disabled(self):
        with (
            patch.dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1"),
            self.assertRaisesRegex(ValueError, "FALLBACK=0"),
        ):
            causal_check.probe(torch.bfloat16)

    @unittest.skipUnless(torch.backends.mps.is_available(), "Needs MPS")
    def test_explicit_mask_on_device(self):
        with patch.dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="0"):
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                with self.subTest(dtype=dtype):
                    causal_check.validate(causal_check.probe(dtype, True), str(dtype))
