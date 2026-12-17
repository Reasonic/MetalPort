"""Numerical and dispatch boundaries for scoped decoder optimizations."""

from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import sys
import torch
from metalport.compiler import decode
from metalport.linear_cache import _supported


class Contracts(unittest.TestCase):
    def test_modified_operation_never_matches(self):
        def alternate(self, hidden_states):
            return self.weight * torch.nn.functional.normalize(hidden_states)

        self.assertFalse(decode._same(alternate, decode._rms))
        self.assertFalse(decode._same(None, decode._rms))

    def test_scope_and_late_replacement(self):
        name = "transformers.models.test.modeling_fixture"
        mod = SimpleNamespace(
            rotate_half=decode.rotate_half, apply_rotary_pos_emb=decode._rotary
        )
        with patch.dict(sys.modules, {name: mod}):
            with ExitStack() as stack:
                decode.attach(stack, name)
                self.assertIsNot(mod.apply_rotary_pos_emb, decode._rotary)
            self.assertIs(mod.apply_rotary_pos_emb, decode._rotary)
            with ExitStack() as stack:
                decode.attach(stack, name)
                mod.apply_rotary_pos_emb = None
            self.assertIsNone(mod.apply_rotary_pos_emb)


@unittest.skipUnless(_supported(), "Requires validated MPS runtime")
class Fusions(unittest.TestCase):
    @torch.no_grad()
    def test_normalization_orders(self):
        for width in (64, 80, 96, 128, 512, 896, 1024, 1536, 2048, 3072):
            for shape in ((1, 1, width), (1, 17, 1, width), (1, 1, 8, width)):
                x = torch.randn(shape, device="mps")
                w = torch.nn.Parameter(torch.randn(width, device="mps"))
                for eps in (1e-6, 1e-5, 1e-4):
                    with self.subTest(shape=shape, eps=eps):
                        layer = SimpleNamespace(weight=w, variance_epsilon=eps)
                        expected = decode._rms(layer, x)
                        actual = decode._normalize(x, w, eps)
                        self.assertTrue(
                            torch.equal(
                                expected.view(torch.int32), actual.view(torch.int32)
                            )
                        )

    @torch.no_grad()
    def test_rotary_separate_halves(self):
        for heads, groups, d in (
            (14, 2, 64),
            (16, 8, 128),
            (3, 1, 96),
            (8, 4, 80),
            (5, 1, 30),
        ):
            q, k = [torch.randn(1, h, 1, d, device="mps") for h in (heads, groups)]
            c, s = (
                torch.randn(1, 1, d, device="mps"),
                torch.randn(1, 1, d, device="mps"),
            )
            for want, got in zip(
                decode._rotary(q, k, c, s), decode._rotate(q, k, c, s)
            ):
                self.assertTrue(
                    torch.equal(want.view(torch.int32), got.view(torch.int32))
                )

    def test_fallback(self):
        x = torch.randn(1, 1, 8, device="mps")
        w = torch.ones(8, device="mps")
        for t in (
            x.half(),
            x.repeat(2, 1, 1),
            x.repeat(1, 2, 1),
            x.cpu(),
            x.repeat(1, 1, 2)[..., 8:],
        ):
            self.assertIsNone(decode._normalize(t, w, 1e-6))
        for eps in (0.0, -1.0, float("nan"), torch.tensor(1.0e-5)):
            self.assertIsNone(decode._normalize(x, w, eps))
        q = x.unsqueeze(1)
        self.assertIsNone(decode._rotate(q, q, x, x.half()))
        self.assertIsNone(decode._rotate(q.expand(-1, -1, 2, -1), q, x, x))
        self.assertIsNone(decode._rotate(q, q, x, w))
