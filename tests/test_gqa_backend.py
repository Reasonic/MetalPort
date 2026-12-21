"""Eligibility, exactness, probe isolation and route accounting for issue #6."""

import os
import unittest
from unittest.mock import patch

import torch

from metalport import autotune, infer_paged, sdpa_layout


class BackendTests(unittest.TestCase):
    def setUp(self):
        for p in (
            patch.dict(os.environ, METALPORT_AUTOTUNE="1"),
            patch.object(autotune, "_cache", {}),
        ):
            p.start()
            self.addCleanup(p.stop)

    def test_release_guard(self):
        for version in ("2.9.1", "2.10.0", "2.11.0rc1", "2.15.0.dev123", "unknown"):
            self.assertFalse(infer_paged._native_gqa_version(version))
        for version in ("2.11.0", "2.14.1", "2.15.0+local"):
            self.assertTrue(infer_paged._native_gqa_version(version))

    def race(self, mismatch=False):
        q = torch.zeros(1, 2, 1, 64)
        k = torch.zeros(1, 1, 1024, 64)
        mask = torch.ones(1, 1024, dtype=torch.bool)
        clock = [0]

        def metal(query=q, key=k, value=k, visible=mask):
            clock[0] += 100
            return query.clone()

        def native(query, key, value, *, attn_mask, enable_gqa):
            clock[0] += 10
            self.assertTrue(enable_gqa)
            self.assertEqual(attn_mask.shape, mask.shape)
            return query * 2 if mismatch else query.clone()

        rng = torch.get_rng_state()
        with (
            patch.object(torch.mps, "synchronize"),
            patch.object(autotune, "perf_counter_ns", side_effect=lambda: clock[0]),
            patch.object(infer_paged, "record") as record,
        ):
            y = infer_paged._compare_gqa(q, k, k, mask, None, metal, native)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        if mismatch:
            self.assertIsNone(y)
            record.assert_not_called()
        else:
            self.assertTrue(torch.equal(y, q))
            record.assert_called_once_with("attention/dense_gqa_native")
        return autotune.reports()[0]

    def test_exact_fast_native_wins(self):
        self.assertEqual(self.race()["selected"], "native")

    def test_zero_first_input_cannot_hide_mismatch(self):
        report = self.race(mismatch=True)
        self.assertEqual(report["selected"], "metal")
        self.assertEqual(report["rejected"]["native"], "independent input mismatch")

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS")
    @torch.inference_mode()
    def test_only_eligible_masks_are_probed_and_failures_keep_metal(self):
        q = torch.ones((1, 4, 1, 64), device="mps", dtype=torch.float16)
        k = torch.ones((1, 2, 1024, 64), device="mps", dtype=q.dtype)
        mask = torch.ones((1, 1024), dtype=torch.bool, device="mps")

        def call(visible, **kwargs):
            return sdpa_layout.checked(
                q, k, k, attn_mask=visible, enable_gqa=True, **kwargs
            )

        with (
            patch.object(torch, "__version__", "2.11.0"),
            patch.object(
                sdpa_layout, "SDPA", return_value=torch.zeros_like(q)
            ) as native,
        ):
            call(None)
            call(mask.unsqueeze(0))
            call(mask, scale=0.125)
            call(mask.float())
            with patch.dict(os.environ, METALPORT_AUTOTUNE="0"):
                expected = call(mask)
            with patch.object(torch, "__version__", "2.10.0"):
                call(mask)
            native.assert_not_called()
            for _ in range(2):
                self.assertTrue(autotune.torch_exact(expected, call(mask)))
            native.assert_called_once()
            self.assertEqual(
                autotune.reports()[-1]["rejected"], {"native": "output mismatch"}
            )

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS")
    @torch.inference_mode()
    def test_replay_with_changing_masks_and_values(self):
        gen = torch.Generator(device="cpu").manual_seed(226)
        for dtype in (torch.float16, torch.bfloat16):
            for m in (1, 2, 4):
                for _ in range(2):
                    tensors = [
                        torch.randn(1, h, n, 64, generator=gen, device="cpu").to(
                            device="mps", dtype=dtype
                        )
                        for h, n in ((8, m), (2, 2051), (2, 2051))
                    ]
                    mask = (torch.rand(m, 2051, generator=gen, device="cpu") > 0.15).to(
                        "mps"
                    )
                    with patch.dict(os.environ, METALPORT_AUTOTUNE="0"):
                        expected = sdpa_layout.checked(*tensors, mask, enable_gqa=True)
                    actual = sdpa_layout.checked(*tensors, mask, enable_gqa=True)
                    self.assertTrue(autotune.torch_exact(expected, actual))
        reports = [t for t in autotune.reports() if t["family"] == "gqa_backend"]
        eligible = infer_paged._native_gqa_version(str(torch.__version__))
        self.assertEqual(len(reports), 6 if eligible else 0)
