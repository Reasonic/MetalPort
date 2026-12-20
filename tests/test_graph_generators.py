"""Explicit MPS generators with ordered mixed precision ATen replay."""

import unittest
from unittest.mock import patch

import torch

from metalport.graph import capture_with_backend


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class GeneratorTests(unittest.TestCase):
    @torch.inference_mode()
    def test_interleaved_draws(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                left, right = [
                    torch.Generator(device="mps").manual_seed(i) for i in (3, 8)
                ]
                a, b = [torch.Generator(device="mps").manual_seed(i) for i in (3, 8)]

                def draw(x, y):
                    return (
                        torch.rand((2, 9), device="mps", dtype=dtype, generator=x),
                        torch.randn(7, device="mps", dtype=dtype, generator=y),
                        torch.randn((2, 5), device="mps", dtype=dtype, generator=x),
                    )

                original = torch.mps.get_rng_state()
                g, outputs = capture_with_backend("aten", draw, left, right)
                self.assertTrue(torch.equal(a.get_state(), left.get_state()))
                for i in range(5):
                    if i == 1:
                        left.manual_seed(236)
                        a.manual_seed(236)
                    if i == 2:
                        g.manual_seed(66)
                    if i == 3:
                        torch.rand(25, device="mps", generator=b)
                        torch.rand(25, device="mps", generator=right)
                    g.replay()
                    for value, want in zip(outputs, draw(a, b), strict=True):
                        self.assertEqual(value.dtype, dtype)
                        self.assertTrue(torch.equal(value, want))
                self.assertTrue(torch.equal(original, torch.mps.get_rng_state()))
                original_fn = g._capture.executable

                def fail(*args):
                    original_fn(*args)
                    raise RuntimeError("after draws")

                with (
                    patch.object(g._capture, "executable", fail),
                    self.assertRaisesRegex(RuntimeError, "after draws"),
                ):
                    g.replay()
                self.assertTrue(torch.equal(a.get_state(), left.get_state()))
                self.assertTrue(torch.equal(b.get_state(), right.get_state()))

    @torch.inference_mode()
    def test_low_precision_like(self):
        self.addCleanup(torch.mps.set_rng_state, torch.mps.get_rng_state())
        for dtype in (torch.float16, torch.bfloat16):
            x = torch.zeros(4, 17, device="mps", dtype=dtype)
            for fn in (torch.randn_like, torch.rand_like):
                g, out = capture_with_backend("aten", fn, x)
                start = torch.mps.get_rng_state()
                g.replay()
                torch.mps.set_rng_state(start)
                self.assertTrue(torch.equal(out, fn(x)))

    @torch.inference_mode()
    def test_abort_multiple_sources(self):
        explicit = torch.Generator(device="mps").manual_seed(620)
        self.addCleanup(torch.mps.set_rng_state, torch.mps.get_rng_state())
        for seed in (None, 7):
            g, outputs = capture_with_backend(
                "aten",
                lambda: (
                    torch.rand(17, device="mps"),
                    torch.randn(17, device="mps", generator=explicit),
                ),
            )
            if seed is not None:
                g.manual_seed(seed)
            expected = explicit.get_state()
            before = torch.mps.get_rng_state()
            old = g._capture.executable
            draws = []

            def fail(*args):
                draws.extend(old(*args))
                raise RuntimeError("discard")

            with (
                patch.object(g._capture, "executable", fail),
                self.assertRaisesRegex(RuntimeError, "discard"),
            ):
                g.replay()
            self.assertTrue(torch.equal(before, torch.mps.get_rng_state()))
            self.assertTrue(torch.equal(explicit.get_state(), expected))
            g.replay()
            for dst, ref in zip(g._capture.destinations, draws, strict=True):
                self.assertTrue(torch.equal(dst, ref))
