"""Single-vector projection, storage safety and automatic CLI routing."""

import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

import metalport
from metalport import linear_cache
from metalport.__main__ import main
from metalport.runtime import Unsupported


def matrix(rows=1024, width=512):
    return torch.nn.Parameter(torch.randn(rows, width, device="mps").bfloat16().float())


class SessionTests(unittest.TestCase):
    def test_reject_cpu_and_restore_context(self):
        grad = torch.is_grad_enabled()
        with self.assertRaises(Unsupported), metalport.enable("cpu", pack_linear=True):
            self.fail()
        self.assertEqual(torch.is_grad_enabled(), grad)
        with metalport.enable("cpu"):
            self.assertTrue(torch.is_inference_mode_enabled())

    @unittest.skipUnless(torch.backends.mps.is_available(), "Needs MPS")
    def test_unsupported_device(self):
        with (
            patch.object(linear_cache, "_supported", return_value=False),
            metalport.enable("mps", pack_linear=True) as state,
        ):
            self.assertIsNone(state.mode.linear_cache)
            self.assertEqual(state.counts["linear/unsupported_backend"], 1)
            self.assertTrue(torch.is_inference_mode_enabled())


@unittest.skipUnless(linear_cache._supported(), "Needs the validated MPS backend")
class PackedProjection(unittest.TestCase):
    def test_vary_shape_and_input(self):
        for rows, width in ((1024, 512), (768, 1024), (512, 4096), (4096, 768)):
            w = matrix(rows, width)
            xs = [
                torch.randn(*([1] * rank), width, device="mps") for rank in (2, 0, 1, 2)
            ]
            with torch.no_grad():
                expected = [F.linear(x, w) for x in xs]
            with (
                self.subTest(rows=rows, width=width),
                metalport.enable(pack_linear=True) as state,
            ):
                cache = state.mode.linear_cache
                for x, gold in zip(xs, expected):
                    actual = F.linear(x, w)
                    self.assertEqual(actual.shape, gold.shape)
                    self.assertTrue(
                        torch.equal(actual.view(torch.int32), gold.view(torch.int32))
                    )
                self.assertEqual(cache.nbytes, 2 * w.numel())
                self.assertEqual(state.counts["linear/prepared"], 1)
                self.assertEqual(state.counts["linear/packed"], 3)
            self.assertEqual(cache.nbytes, 0)

    def test_inexact_last_element_and_invalidation(self):
        x = torch.ones(1, 512, device="mps")
        w = matrix()
        cache = linear_cache.LinearCache()
        with metalport.enable(pack_linear=cache):
            F.linear(x, w)
        self.assertGreater(cache.nbytes, 0)
        with metalport.enable(pack_linear=cache) as state:
            w[-1, -1] = 1.0001
            for _ in range(2):
                y = F.linear(x, w)
                self.assertTrue(torch.equal(y, F.linear(x, w.detach())))
            self.assertEqual(cache.nbytes, 0)
            self.assertEqual(state.counts["linear/invalidated"], 1)
            self.assertEqual(state.counts["linear/inexact_weight"], 1)
            w.zero_()
            F.linear(x, w)
            self.assertEqual(cache.nbytes, 2 * w.numel())
            self.assertTrue(torch.equal(F.linear(x, w), torch.zeros_like(y)))
        del w
        gc.collect()
        self.assertEqual(cache.nbytes, 0)
        self.assertFalse(cache.entries)

    def test_first_reduction_mismatch_is_rejected(self):
        x = torch.ones(1, 512, device="mps")
        w = matrix()
        with (
            metalport.enable(pack_linear=True) as state,
            patch.object(
                linear_cache,
                "_project",
                return_value=torch.zeros(1, 1024, device="mps"),
            ) as candidate,
        ):
            for _ in range(2):
                self.assertTrue(torch.equal(F.linear(x, w), F.linear(x, w.detach())))
            self.assertEqual(candidate.call_count, 1)
            self.assertEqual(state.counts["linear/reduction_mismatch"], 1)
            self.assertEqual(state.mode.linear_cache.nbytes, 0)

    def test_skip_unsafe_calls(self):
        w = matrix()
        x = torch.randn(1, 512, device="mps")
        with torch.inference_mode():
            untracked = matrix()
        with metalport.enable(pack_linear=True) as state:
            for a, b, bias in (
                (x, w, torch.zeros(1024, device="mps")),
                (x, untracked, None),
                (x.repeat(2, 1), w, None),
                (x, w.detach(), None),
                (x, matrix(512, 512), None),
                (x, matrix(1025, 512), None),
                (x, torch.nn.Parameter(matrix(512, 1024).t()), None),
                (torch.randn(513, device="mps")[1:], w, None),
            ):
                self.assertTrue(
                    torch.equal(F.linear(a, b, bias), F.linear(a, b.detach(), bias))
                )
            with torch.enable_grad():
                self.assertTrue(F.linear(x, w).requires_grad)
            with torch.autocast("mps", dtype=torch.float16):
                self.assertEqual(F.linear(x, w).dtype, torch.float16)
            self.assertFalse(state.mode.linear_cache.entries)
            state.mode.linear_cache.limit = 1
            F.linear(x, w)
            self.assertFalse(state.mode.linear_cache.entries)

    def test_unmodified_cli_script(self):
        with TemporaryDirectory() as root:
            entry = Path(root) / "predict.py"
            entry.write_text("""import torch
layer = torch.nn.Linear(512,1024,bias=False).bfloat16().float().cuda().eval()
x = torch.randn(1,512,device='cuda')
a = layer(x)
b = layer(x)
assert b.is_mps and torch.equal(a,b)
""")
            report = Path(root) / "result.json"
            main(["run", "--pack-linear", "--report", str(report), str(entry)])
            calls = json.loads(report.read_text())["calls"]
            self.assertEqual(calls["linear/prepared"], 1)
            self.assertEqual(calls["linear/packed"], 1)
