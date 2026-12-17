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
    return torch.nn.Parameter(
        (torch.randn(rows, width, device="mps") * 0.02).bfloat16().float()
    )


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
                self.assertEqual(cache.nbytes, 3 * w.numel() // 2)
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
            w.fill_(0.0625)
            F.linear(x, w)
            self.assertEqual(cache.nbytes, 3 * w.numel() // 2)
            self.assertTrue(torch.equal(F.linear(x, w), F.linear(x, w.detach())))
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

    def test_aligned_offset_and_live_bias(self):
        w = matrix()
        b = torch.nn.Parameter(torch.randn(1024, device="mps"))
        with metalport.enable(pack_linear=True) as state:
            for _ in range(4):
                x = torch.randn(2, 512, device="mps")[1]
                b.add_(0.25)
                self.assertTrue(
                    torch.equal(
                        F.linear(x, w, b).view(torch.int32),
                        F.linear(x, w.detach(), b).view(torch.int32),
                    )
                )
            self.assertEqual(state.counts["linear/packed"], 3)
            self.assertTrue(torch.equal(F.linear(x, w), F.linear(x, w.detach())))
            self.assertEqual(state.counts["linear/invalidated"], 1)

    def test_small_batches_with_bias_and_views(self):
        for n in (2, 4, 8):
            for biased in (True, False):
                w = matrix()
                b = (
                    torch.nn.Parameter(torch.randn(1024, device="mps"))
                    if biased
                    else None
                )
                with (
                    self.subTest(n=n, biased=biased),
                    metalport.enable(pack_linear=True) as state,
                ):
                    for _ in range(3):
                        x = torch.randn(n + 1, 512, device="mps")[1:].reshape(
                            2, n // 2, 512
                        )
                        self.assertTrue(
                            torch.equal(
                                F.linear(x, w, b).view(torch.int32),
                                F.linear(x, w.detach(), b).view(torch.int32),
                            )
                        )
                    self.assertEqual(state.counts["linear/packed"], 2)
                    # Decode takes priority even after a short prompt.
                    for t in (x[0, 0], x, x[0, 0]):
                        self.assertTrue(
                            torch.equal(F.linear(t, w, b), F.linear(t, w.detach(), b))
                        )
                    self.assertEqual(state.counts["linear/packed"], 3)
                    self.assertEqual(state.counts["linear/invalidated"], 1)

    def test_last_batch_value_checked(self):
        x = torch.ones(8, 512, device="mps")
        w = matrix()
        with metalport.enable(pack_linear=True) as state:
            gold = F.linear(x, w.detach())
            bad = gold.clone()
            bad[-1, -1] = float("inf")
            with patch.object(linear_cache, "_project", return_value=bad):
                for _ in range(2):
                    self.assertTrue(torch.equal(F.linear(x, w), gold))
            self.assertEqual(state.counts["linear/reduction_mismatch"], 1)
            self.assertEqual(state.counts["linear/packed"], 0)

    def test_compact_exceptions(self):
        w = matrix()
        with metalport.enable(pack_linear=True) as state:
            w[0, :12] = w.new_tensor(
                [
                    0.0,
                    -0.0,
                    2**-22,
                    4.0,
                    0.125,
                    0.125,
                    -0.1875,
                    0.125,
                    2**-16,
                    -0.25,
                    0.5,
                    -0.125,
                ]
            )
            for i in range(5):
                x = torch.randn(512, device="mps")
                self.assertTrue(
                    torch.equal(
                        F.linear(x, w).view(torch.int32),
                        F.linear(x, w.detach()).view(torch.int32),
                    )
                )
            self.assertEqual(state.counts["linear/packed"], 4)
            self.assertEqual(state.mode.linear_cache.nbytes, 3 * w.numel() // 2)

    def test_dense_exceptions_recheck_and_budget(self):
        for compact, fits in ((True, True), (True, False), (False, True)):
            w = matrix()
            cache = linear_cache.LinearCache(compact=compact)
            cache.limit = 2 * w.numel() if fits else 3 * w.numel() // 2
            with metalport.enable(pack_linear=cache) as state:
                w.fill_(0.5)
                for _ in range(4):
                    x = torch.randn(512, device="mps")
                    self.assertTrue(
                        torch.equal(F.linear(x, w), F.linear(x, w.detach()))
                    )
                self.assertEqual(cache.nbytes, 2 * w.numel() if fits else 0)
                self.assertEqual(state.counts["linear/wide_retry"], int(compact))
                self.assertEqual(
                    state.counts["linear/packed"], (3 - int(compact)) if fits else 0
                )
                self.assertEqual(
                    state.counts["linear/check_batch"], int(compact) + int(fits)
                )

    def test_skip_unsafe_calls(self):
        w = matrix()
        x = torch.randn(1, 512, device="mps")
        with torch.inference_mode():
            untracked = matrix()
        with metalport.enable(pack_linear=True) as state:
            for a, b, bias in (
                (x, w, torch.zeros(1024, device="mps")),
                (x, untracked, None),
                (x.repeat(3, 1), w, None),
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

    def test_mixed_checks_use_one_readback(self):
        w1, w2, w3 = matrix(), matrix(), matrix()
        x = torch.ones(1, 512, device="mps")
        with metalport.enable(pack_linear=True) as state:
            cache = state.mode.linear_cache
            # The discarded bit belongs to the last SIMD group.
            w2[-1, -1] = 1.0001
            for w in (w1, w2, w3):
                self.assertTrue(torch.equal(F.linear(x, w), F.linear(x, w.detach())))
            self.assertEqual(state.counts["linear/check_batch"], 0)
            self.assertEqual(state.counts["linear/packed"], 0)
            # First reuse is of the rejected weight. It must stay on PyTorch.
            for w in (w2, w3, w1):
                self.assertTrue(torch.equal(F.linear(x, w), F.linear(x, w.detach())))
            self.assertEqual(cache.nbytes, 3 * w1.numel())
            self.assertEqual(state.counts["linear/check_batch"], 1)
            self.assertEqual(state.counts["linear/inexact_weight"], 1)
            self.assertEqual(state.counts["linear/packed"], 2)

    def test_pending_version_change_and_discard(self):
        w = matrix()
        x = torch.ones(512, device="mps")
        with metalport.enable(pack_linear=True) as state:
            cache = state.mode.linear_cache
            F.linear(x, w)
            w.fill_(0.0625)
            self.assertTrue(torch.equal(F.linear(x, w), F.linear(x, w.detach())))
            self.assertTrue(torch.equal(F.linear(x, w), F.linear(x, w.detach())))
            self.assertEqual(state.counts["linear/invalidated"], 1)
            self.assertEqual(cache.nbytes, 3 * w.numel() // 2)
            transient = matrix()
            F.linear(x, transient)
            del transient
            gc.collect()
            self.assertEqual(cache.nbytes, 3 * w.numel() // 2)
            self.assertFalse(cache._pending)
            cache.clear()
            self.assertFalse(cache.entries)
            self.assertEqual(cache.nbytes, 0)

    def test_budget_reclaimed_before_reservation(self):
        a, b = matrix(), matrix()
        x = torch.ones(512, device="mps")
        with metalport.enable(pack_linear=True) as state:
            a[0, 0] = 1.0001
            cache = state.mode.linear_cache
            cache.limit = 3 * a.numel() // 2
            F.linear(x, a)
            F.linear(x, b)
            self.assertEqual(state.counts["linear/inexact_weight"], 1)
            self.assertEqual(cache.nbytes, cache.limit)
            self.assertTrue(torch.equal(F.linear(x, b), F.linear(x, b.detach())))
            self.assertEqual(state.counts["linear/packed"], 1)
            self.assertEqual(state.counts["linear/check_batch"], 2)

    def test_batch_rollover_rejects_bad_output_in_isolation(self):
        weights = [matrix() for _ in range(4)]
        x = torch.ones(512, device="mps")
        with (
            patch.object(linear_cache, "_BATCH", 2),
            metalport.enable(pack_linear=True) as state,
        ):
            for i, w in enumerate(weights):
                gold = F.linear(x, w.detach())
                if i == 1:
                    bad = gold.clone()
                    bad[-1] = float("inf")
                    with patch.object(linear_cache, "_project", return_value=bad):
                        self.assertTrue(torch.equal(F.linear(x, w), gold))
                else:
                    self.assertTrue(torch.equal(F.linear(x, w), gold))
            for w in weights:
                self.assertTrue(torch.equal(F.linear(x, w), F.linear(x, w.detach())))
            self.assertEqual(state.counts["linear/reduction_mismatch"], 1)
            self.assertEqual(state.counts["linear/prepared"], 3)
            self.assertEqual(state.counts["linear/check_batch"], 2)
            self.assertEqual(state.counts["linear/packed"], 3)

    def test_session_exit_validates_unused_candidates(self):
        cache = linear_cache.LinearCache()
        w = matrix()
        x = torch.ones(512, device="mps")
        with metalport.enable(pack_linear=cache) as state:
            F.linear(x, w)
            self.assertEqual(state.counts["linear/prepared"], 0)
        self.assertEqual(state.counts["linear/prepared"], 1)
        self.assertFalse(cache._pending)
        with metalport.enable(pack_linear=cache) as state:
            self.assertTrue(torch.equal(F.linear(x, w), F.linear(x, w.detach())))
            self.assertEqual(state.counts["linear/packed"], 1)
            self.assertEqual(state.counts["linear/check_batch"], 0)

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
