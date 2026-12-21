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


class DecodeCheck(unittest.TestCase):
    def test_grouped_reference(self):
        from benchmarks.community.decode_check import reference

        g = torch.Generator().manual_seed(1602)
        q = torch.randn(1, 8, 1, 32, generator=g).bfloat16()
        k, v = [torch.randn(1, 2, 101, 32, generator=g).bfloat16() for _ in range(2)]
        for mask in (
            None,
            torch.arange(101)[None] < 99,
            torch.linspace(-1, 1, 101)[None],
        ):
            control = torch.nn.functional.scaled_dot_product_attention(
                q.double(),
                k.double().repeat_interleave(4, 1),
                v.double().repeat_interleave(4, 1),
                attn_mask=mask.double()
                if mask is not None and mask.is_floating_point()
                else mask,
                scale=0.125,
            )
            torch.testing.assert_close(reference(q, k, v, 0.125, mask), control)

    def test_wrong_single_query_fails_after_good_prefill(self):
        from benchmarks.community import decode_check

        sample = source_result()
        ref = torch.ones(1, 4, 1, 32)
        audit = decode_check.Audit()
        for _ in range(192):
            audit.record(ref, ref, (1, 1, 1602, 32))
        ok = audit.summary()
        sample.update(fp32_decode=True, decode_check=dict(masked=ok, native=ok))
        rows = compare.qwen(sample)
        self.assertIn("FP32 attention", rows[0])
        self.assertTrue(all("Local only" in row for row in rows))
        for bad in (
            dict(ok, failures=1),
            dict(ok, max_finite_relative=0.051),
            dict(ok, calls=191),
            dict(ok, max_finite_relative=float("nan")),
            None,
        ):
            sample["decode_check"]["masked"] = bad
            with self.assertRaisesRegex(ValueError, "single-query"):
                compare.qwen(sample)

    def test_nonfinite_and_bad_values_are_counted(self):
        from benchmarks.community import decode_check

        audit = decode_check.Audit()
        ref = torch.ones(1, 4, 1, 32)
        for scale in [1.0, 0.0, float("nan"), float("inf")]:
            audit.record(ref * scale, ref, (1, 1, 1602, 32))
        self.assertEqual(audit.failures, 3)
        self.assertEqual(audit.examples[0]["call"], 2)
        self.assertIsNone(audit.examples[1]["relative"])
        with self.assertRaises(ValueError):
            decode_check.validate(audit.summary(), 4)
