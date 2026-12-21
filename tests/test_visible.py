"""Cache staging, aliasing and probability consumers under dynamic replay."""

import unittest
from unittest.mock import patch
import torch
from torch import nn
from torch.export import Dim
from metalport.graph import capture_dynamic
from metalport.runtime import Unsupported, session


class Step(nn.Module):
    def forward(self, x, y, positions):
        x.add_(1.0)
        y.index_copy_(0, positions, x)
        return x, y


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class Visible(unittest.TestCase):
    @torch.inference_mode()
    def test_two_buffers_and_failed_write(self):
        b = Dim("updates", min=2, max=8)
        args = (
            torch.zeros(3, 5, device="mps"),
            torch.zeros(8, 5, device="mps"),
            torch.arange(3, device="mps"),
        )
        axes = ({0: b}, {}, {0: b})
        net = Step().eval()
        for mutable in ((), (0,), (1,), (0, 0), (-1,), [0], (True,)):
            with self.assertRaises(Unsupported):
                capture_dynamic(net, args, axes, mutable_inputs=mutable)
        g = capture_dynamic(net, args, axes, mutable_inputs=(0, 1))
        x, y, pos = args
        self.assertEqual(x.sum().item(), 0.0)
        with self.assertRaisesRegex(Unsupported, "index"):
            g.replay(x, y, pos + 7)
        self.assertEqual(g.replays, 0)
        self.assertEqual(x.sum().item() + y.sum().item(), 0.0)
        with patch.object(net, "forward", side_effect=AssertionError):
            outputs = g.replay(*args)
            self.assertTrue(torch.equal(y[:3], x))
            self.assertTrue(torch.equal(x, torch.ones_like(x)))
            g.replay(*args)
            self.assertTrue(torch.equal(x, torch.full_like(x, 2)))
            self.assertTrue(torch.equal(outputs[0], torch.ones_like(x)))
        with self.assertRaisesRegex(Unsupported, "disjoint"):
            g.replay(y[:3], y, pos)
        with self.assertRaisesRegex(Unsupported, "disjoint"):
            g.replay(y[1:4], y, pos)
        # Staged replay supports nonzero offsets when byte ranges are
        # disjoint. Preserve both guards, including on a failed second write.
        storage = torch.full((13, 5), -7., device="mps")
        left, right = storage[1:4], storage[4:12]
        before = storage.clone()
        with self.assertRaisesRegex(Unsupported, "index"):
            g.replay(left, right, pos + 7)
        self.assertTrue(torch.equal(storage, before))
        g.replay(left, right, pos)
        expected = before.clone()
        expected[1:7] += 1
        self.assertTrue(torch.equal(storage, expected))

    @torch.inference_mode()
    def test_parameter_alias(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("table", torch.zeros(7, 3, device="mps"))

            def forward(self, x):
                x.copy_(x + 1)
                return x + self.table[: x.size(0)]

        net = Model().eval()
        dim = Dim("rows", min=2, max=6)
        args = (torch.ones(3, 3, device="mps"),)
        g = capture_dynamic(net, args, ({0: dim},), mutable_inputs=(0,))
        with self.assertRaisesRegex(Unsupported, "disjoint"):
            g.replay(net.table[:3])
        self.assertFalse(net.table.any())

    @torch.inference_mode()
    def test_state_attention(self):
        from benchmarks.field.visible import state

        for name in ("slice", "index", "scatter", "ema", "rolling"):
            with self.subTest(name=name):
                row = {}
                state(name, row)
                self.assertEqual(row["rollback"], 5)

    @torch.inference_mode()
    def test_probability_consumers(self):
        from benchmarks.field.visible import examples

        for group, name in (
            ("weights", "entropy"),
            ("weights", "scores"),
            ("weights", "second_value"),
            ("sparse", "einsum"),
            ("sparse", "vecdot"),
            ("reductions", "variance"),
        ):
            with self.subTest(name=name):
                net, args, axes = examples(group, name)
                graph = capture_dynamic(net, args[0], axes, fuse_attention=True)
                with session("mps") as counts:
                    for a in args[1:3]:
                        torch.testing.assert_close(
                            graph.replay(*a), net(*a), rtol=5e-5, atol=6e-6
                        )
                    self.assertEqual(counts["compiler/fused_region"], 2)

    @torch.inference_mode()
    def test_trace_cleanup(self):
        class Cached(nn.Module):
            def __init__(self):
                super().__init__()
                self.cached = None

            def forward(self, x):
                self.cached = x.cos()
                return x * self.cached

        net = Cached().eval()
        x = torch.randn(3, 4, device="mps")
        g = capture_dynamic(net, (x,), ({0: Dim("rows", min=1, max=8)},))
        self.assertIsNone(net.cached)
        torch.testing.assert_close(g.replay(x), net(x))
