"""Focused regressions for score decomposition and data-dependent cache writes."""

import unittest

import torch

from benchmarks.field.compact import state_case
from benchmarks.field.composed import MODIFIERS, score_case
from metalport.compiler.attention import compile_attention
from metalport.graph_state import _compact_write
from metalport.runtime import Unsupported, session


class Composite(unittest.TestCase):
    def test_module(self):
        class Score(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = torch.nn.Sequential(
                    torch.nn.GELU(approximate="tanh"),
                    torch.nn.Softplus(beta=1.25),
                    torch.nn.Hardswish(),
                )

            def forward(self, s, b, h, i, j):
                return self.net(s)

        self.assertIn("MP_HAS_CURVATURE", compile_attention(Score()).args[3])

    def test_unsupported(self):
        for fn in (
            lambda s, b, h, i, j: torch.pow(s, j),
            lambda s, b, h, i, j: s**33,
            lambda s, b, h, i, j: torch.nn.functional.relu6(s, inplace=True),
            lambda s, b, h, i, j: torch.nn.functional.gelu(s, approximate="invalid"),
            lambda s, b, h, i, j: torch.add(s, s, alpha=float("nan")),
            lambda s, b, h, i, j: torch.div(s, s, rounding_mode="floor"),
            lambda s, b, h, i, j: torch.nn.functional.softplus(s, beta=0.0),
        ):
            with self.subTest(fn=fn), self.assertRaises(Unsupported):
                compile_attention(fn)

    def test_inplace_and_alias(self):
        dest = torch.arange(12, dtype=torch.float32).view(3, 4).T
        old = dest.clone()
        for slots, values, masked in (
            ([-1, 11], torch.ones(2), False),
            ([0, 12], torch.ones(2), False),
            ([-13], torch.ones(1), False),
            ([1], dest[0, :1], False),
            ([[True, False, True]], torch.ones(7), True),
        ):
            with self.assertRaises(Unsupported):
                _compact_write(dest, torch.tensor(slots), values, masked=masked)
            self.assertTrue(torch.equal(dest, old))
        _compact_write(dest, torch.tensor([-1, 11]), torch.tensor([2.0, 3.0]), True)
        self.assertEqual(dest[-1, -1].item(), 16.0)
        _compact_write(
            dest, torch.tensor([[True, False, True]]), torch.arange(9.0), masked=True
        )
        self.assertTrue(torch.equal(dest[:, ::2], torch.arange(8.0).reshape(4, 2)))


@unittest.skipUnless(torch.backends.mps.is_available(), "MPS required")
class OnDevice(unittest.TestCase):
    def test_score_derivatives(self):
        for op in MODIFIERS:
            with self.subTest(op=op):
                score_case(op, "learned", 9007)

    def test_rollback(self):
        for op, view in (
            ("put", "transpose"),
            ("put_add", "diagonal"),
            ("masked_scatter", "step"),
            ("exp_log_chain", "split"),
        ):
            with self.subTest(op=op, view=view):
                state_case(op, view, 4901)

    def test_logaddexp_ties(self):
        # A tie must keep the nonzero mixed derivative, even though the
        # forward expansion internally selects the larger argument.
        for op in (torch.logaddexp, torch.logaddexp2):
            q = torch.zeros((1, 1, 1, 2), device="mps", requires_grad=True)
            k = torch.eye(2, device="mps").view(1, 1, 2, 2)
            with session("mps", _training=True):
                fn = compile_attention(lambda s, b, h, i, j: op(s, -s))
                out = fn(q, k, k, scale=1.0)
                grad = torch.autograd.grad(out[..., 0].sum(), q, create_graph=True)[0]
                second = torch.autograd.grad(grad.sum(), q)[0]
                scale = 1.0 if op is torch.logaddexp else 0.6931471805599453
                torch.testing.assert_close(
                    second.cpu().flatten(), torch.tensor([0.25, -0.25]) * scale
                )
