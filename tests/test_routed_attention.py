"""Selection, provenance and layout contracts for exported attention."""

import unittest
import torch
from torch import nn
from torch.export import Dim
from metalport.graph import capture_dynamic
from metalport.runtime import Unsupported, session


class Weighted(nn.Module):
    def __init__(self, count, expose=False):
        super().__init__()
        self.count = count
        self.expose = expose

    def forward(self, scores, v):
        logits, ids = scores.topk(self.count)
        probs = logits.softmax(-1)
        values = v.unsqueeze(-3).expand(*ids.shape[:-1], v.size(-2), v.size(-1))
        selected = values.gather(-2, ids.unsqueeze(-1).expand(*ids.shape, v.size(-1)))
        out = (probs.unsqueeze(-1) * selected).sum(-2)
        if self.expose:
            return out, probs
        return out, ids


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class RoutedAttention(unittest.TestCase):
    @torch.inference_mode()
    def test_selection_bounds_and_ties(self):
        m = Dim("queries", min=2, max=17)
        for count in (1, 33, 65, 128):
            with self.subTest(k=count), session("mps") as stats:
                net = Weighted(count).eval()

                def inputs(q):
                    a = torch.randn(2, q, 157, device="mps")
                    v = torch.randn(2, 157, 71, device="mps")
                    a[0].round_()
                    a[1, 0].fill_(-torch.inf)
                    return a, v

                g = capture_dynamic(net, inputs(7), ({1: m}, {}), fuse_attention=True)
                for q in (2, 17):
                    args = inputs(q)
                    out, ids = g.replay(*args)
                    ref, want = net(*args)
                    self.assertTrue(torch.equal(ids, want))
                    torch.testing.assert_close(
                        out, ref, atol=4e-6, rtol=4e-5, equal_nan=True
                    )
                self.assertEqual(stats["compiler/selected_attention"], 2)

    @torch.inference_mode()
    def test_visible_weights_and_excess_count(self):
        m = Dim("queries", min=2, max=9)
        a = torch.randn(2, 7, 160, device="mps")
        v = torch.randn(2, 160, 64, device="mps")
        net = Weighted(5, True).eval()
        g = capture_dynamic(net, (a, v), ({1: m}, {}), fuse_attention=True)
        with session("mps") as stats:
            torch.testing.assert_close(g.replay(a, v), net(a, v), rtol=3e-5, atol=5e-6)
            self.assertEqual(stats["compiler/attention_weights"], 1)
        with self.assertRaisesRegex(Unsupported, "No supported attention"):
            capture_dynamic(
                Weighted(129).eval(), (a, v), ({1: m}, {}), fuse_attention=True
            )

    @torch.inference_mode()
    def test_smaller_value_bank(self):
        m = Dim("queries", min=2, max=9)
        a = torch.randn(2, 7, 40, device="mps")
        v = torch.randn(2, 11, 16, device="mps")
        g = capture_dynamic(
            Weighted(5).eval(), (a, v), ({1: m}, {}), fuse_attention=True
        )
        with session("mps") as stats, self.assertRaisesRegex(Unsupported, "extent"):
            g.replay(a, v)
        self.assertFalse(stats["compiler/selected_attention"])

    @torch.inference_mode()
    def test_topk_partial_bank(self):
        class Select(nn.Module):
            def forward(self, a, v):
                return v.gather(-1, a.topk(2).indices)

        scores = torch.arange(13, device="mps", dtype=torch.float32).repeat(4, 1)
        v = torch.rand(4, 7, device="mps")
        b = Dim("batch", min=2, max=7)
        net = Select().eval()
        g = capture_dynamic(net, (scores, v), ({0: b}, {0: b}))
        with self.assertRaisesRegex(Unsupported, "index"):
            g.replay(scores, v)
        self.assertTrue(torch.equal(g.replay(-scores, v), net(-scores, v)))

    @torch.inference_mode()
    def test_overwritten_topk(self):
        class Overwrite(nn.Module):
            def forward(self, a, v, indices):
                ids = a.topk(2).indices
                ids.copy_(indices)
                return v.gather(-1, ids)

        scores = torch.rand(3, 8, device="mps")
        v = torch.rand_like(scores)
        idx = torch.full((3, 2), 7, device="mps", dtype=torch.long)
        b = Dim("batch", min=2, max=6)
        g = capture_dynamic(Overwrite().eval(), (scores, v, idx), ({0: b},) * 3)
        with self.assertRaisesRegex(Unsupported, "index"):
            g.replay(scores, v, idx + 1)
        self.assertTrue(torch.equal(g.replay(scores, v, idx), v.gather(-1, idx)))

    @torch.inference_mode()
    def test_sdpa_mask_and_explicit_scale(self):
        class Window(nn.Module):
            def forward(self, q, k, v, mask):
                return torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, mask, scale=0.175
                )

        def inputs(n):
            return (
                torch.randn(2, n, 3, 5, 16, device="mps"),
                torch.randn(2, n, 3, 9, 16, device="mps"),
                torch.randn(2, n, 3, 9, 11, device="mps"),
                torch.rand(2, 1, 1, 5, 9, device="mps") > 0.2,
            )

        b = Dim("windows", min=1, max=5)
        g = capture_dynamic(
            Window().eval(),
            inputs(2),
            ({1: b}, {1: b}, {1: b}, {}),
            fuse_attention=True,
        )
        for n in (1, 5):
            q, k, v, mask = inputs(n)
            mask[..., 0] = True
            ref = ((q @ k.transpose(-2, -1)) * 0.175).masked_fill(
                ~mask, -torch.inf
            ).softmax(-1) @ v
            torch.testing.assert_close(
                g.replay(q, k, v, mask), ref, rtol=4e-5, atol=5e-6
            )

    @torch.inference_mode()
    def test_activations_and_shapes(self):
        from benchmarks.field.routed import attention_inputs

        for kind in (
            "shared_keys",
            "bmm",
            "log_sigmoid",
            "soft_shrink",
            "gelu_tanh",
            "addcmul",
        ):
            with self.subTest(kind=kind):
                net, args, axes = attention_inputs(kind)
                g = capture_dynamic(net, args[0], axes, fuse_attention=True)
                torch.testing.assert_close(
                    g.replay(*args[1]), net(*args[1]), atol=5e-6, rtol=4e-5
                )
