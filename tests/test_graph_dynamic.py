"""Check dynamic input contracts and dataflow fusion without model downloads."""

import unittest
from unittest.mock import patch

import torch
from torch.export import Dim
from metalport.graph import capture_dynamic
from metalport.runtime import Unsupported, session


class ScoreProgram(torch.nn.Module):
    def forward(self, q, k, v, bias, mask):
        raw = q @ k.transpose(-1, -2)
        z = torch.tanh((raw * 0.125 + bias) / 1.7) * 1.7
        z = z + torch.log1p(z.abs()) * 0.03 - (z**2) * 0.125
        z = z.masked_fill(~mask, -torch.inf)
        return z.softmax(-1) @ v


def sample(b=2, m=7, n=19):
    q, k, v = [
        torch.randn(b, 3, t, d, device="mps") for t, d in [(m, 32), (n, 32), (n, 16)]
    ]
    bias = torch.randn(1, 3, m, n, device="mps") * 0.1
    mask = torch.rand(b, 1, 1, n, device="mps") > 0.15
    mask[..., 0] = True
    return q, k, v, bias, mask


def shapes():
    b = Dim("batch", min=1, max=4)
    m = Dim("queries", min=3, max=128)
    n = Dim("keys", min=4, max=512)
    return ({0: b, 2: m}, {0: b, 2: n}, {0: b, 2: n}, {2: m, 3: n}, {0: b, 3: n})


@unittest.skipUnless(torch.backends.mps.is_available(), "Requires MPS")
class DynamicTests(unittest.TestCase):
    @torch.inference_mode()
    def test_one_export_new_storage_and_no_python_reentry(self):
        net = ScoreProgram().eval()
        for fused in (False, True):
            g = capture_dynamic(net, sample(), shapes(), fuse_attention=fused)
            self.assertEqual(g.fusions, int(fused))
            if fused:
                targets = [n.target for n in g.program.graph.nodes]
                self.assertNotIn(torch.ops.aten.softmax.int, targets)
                self.assertNotIn(torch.ops.aten.matmul.default, targets)
            with (
                session("mps") as counts,
                patch("torch.export.export", side_effect=AssertionError),
            ):
                for args in (
                    sample(),
                    sample(1, 3, 512),
                    sample(4, 57, 130),
                    sample(2, 7, 19),
                ):
                    expected = net(*args)
                    with patch.object(net, "forward", side_effect=AssertionError):
                        actual = g.replay(*args)
                    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=4e-6)
                self.assertEqual(counts["compiler/fused_region"], 4 * int(fused))
            self.assertEqual(g.replays, 4)
            g.reset()
            with self.assertRaises(Unsupported):
                g.replay(*sample())

    @torch.inference_mode()
    def test_guard_before_launch(self):
        net = ScoreProgram().eval()
        g = capture_dynamic(net, sample(), shapes(), fuse_attention=True)
        q, k, v, bias, mask = sample()
        with session("mps") as counts:
            for args in [
                sample(5),
                sample(m=2),
                sample(n=513),
                (q, k[:1], v, bias, mask),
                (q.half(), k, v, bias, mask),
                (q.cpu(), k, v, bias, mask),
                (q[:, :2].contiguous(), k, v, bias, mask),
                (q, k, v, bias),
            ]:
                with self.assertRaises(Unsupported):
                    g.replay(*args)
            self.assertEqual(counts["compiler/fused_region"], 0)
            self.assertEqual(g.replays, 0)
            g.replay(*sample())
            self.assertEqual(counts["compiler/fused_region"], 1)

    @torch.inference_mode()
    def test_all_masked_matches_explicit_softmax(self):
        net = ScoreProgram().eval()
        g = capture_dynamic(net, sample(), shapes(), fuse_attention=True)
        for n in (19, 257):
            args = sample(n=n)
            args[-1][0].zero_()
            args[-1][1, ..., : n - 1] = False
            args[-1][1, ..., -1] = True
            torch.testing.assert_close(
                g.replay(*args), net(*args), equal_nan=True, rtol=2e-5, atol=2e-6
            )

    @torch.inference_mode()
    def test_observable_probabilities_and_reductions(self):
        class Weights(torch.nn.Module):
            def forward(self, q, k, v):
                p = (q @ k.transpose(-1, -2)).softmax(-1)
                return p @ v, p

        class Reduction(torch.nn.Module):
            def forward(self, q, k, v):
                s = q @ k.transpose(-1, -2)
                return (s - s.mean(-1, keepdim=True)).softmax(-1) @ v

        for net in (Weights(), Reduction()):
            graph = capture_dynamic(
                net.eval(), sample()[:3], shapes()[:3], fuse_attention=True
            )
            with session("mps") as counts:
                for n in (7, 131, 512):
                    args = sample(n=n)[:3]
                    torch.testing.assert_close(
                        graph.replay(*args), net(*args), rtol=3e-5, atol=5e-6
                    )
                self.assertEqual(counts["compiler/weighted_attention"], 3)
                self.assertEqual(
                    counts["compiler/attention_weights"],
                    3 if isinstance(net, Weights) else 0,
                )

    @torch.inference_mode()
    def test_embedding_and_mutation(self):
        n = Dim("tokens", min=2, max=16)
        table = torch.nn.Embedding(10, 7, device="mps").eval()
        ids = torch.arange(4, device="mps")
        g = capture_dynamic(table, (ids,), ({0: n},))
        self.assertTrue(torch.equal(g.replay(ids), table(ids)))
        with self.assertRaisesRegex(Unsupported, "index"):
            g.replay(ids + 10)

        class Bad(torch.nn.Module):
            def forward(self, x):
                return x.view(-1).add_(1)

        with self.assertRaises(Unsupported):
            capture_dynamic(Bad().eval(), (ids,), ({0: n},))
        self.assertTrue(torch.equal(ids, torch.arange(4, device="mps")))

    @torch.inference_mode()
    def test_flash_dynamic_suffix_and_slopes(self):
        from metalport.attention import flash_attn_func

        class Flash(torch.nn.Module):
            def forward(self, q, k, v, slopes):
                return flash_attn_func(
                    q,
                    k,
                    v,
                    softmax_scale=0.25,
                    causal=True,
                    window_size=(5, -1),
                    softcap=1.7,
                    alibi_slopes=slopes,
                )

        def data(b, m, n):
            return tuple(
                torch.randn(b, length, heads, 16, device="mps")
                for length, heads in [(m, 4), (n, 2), (n, 2)]
            ) + (torch.rand(4, device="mps"),)

        b, m, n = [Dim(s, min=1, max=256) for s in ("batch", "query", "keys")]
        net = Flash().eval()
        graph = capture_dynamic(
            net,
            data(2, 9, 17),
            ({0: b, 1: m}, {0: b, 1: n}, {0: b, 1: n}, {}),
            fuse_attention=True,
        )
        self.assertEqual(graph.fusions, 1)
        with session("mps") as counts:
            for batch, rows, keys in [(1, 1, 20), (3, 20, 9), (2, 37, 193)]:
                args = data(batch, rows, keys)
                x = graph.replay(*args)
                torch.testing.assert_close(x, net(*args), rtol=3e-5, atol=4e-6)
            self.assertEqual(counts["compiler/fused_region"], 3)

    @torch.inference_mode()
    def test_sdpa_and_restore(self):
        from metalport._compiler_state import export_attention
        from torch._dynamo import config

        class Attention(torch.nn.Module):
            def forward(self, q, k, v):
                return torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, is_causal=True
                )

        cache = config.fake_tensor_cache_enabled
        s = Dim("tokens", min=10, max=180)
        net = Attention().eval()

        def inputs(n):
            return tuple(torch.randn(1, 2, n, 32, device="mps") for _ in range(3))

        args = inputs(31)
        graph = capture_dynamic(net, args, ({2: s},) * 3, fuse_attention=True)
        self.assertEqual(graph.fusions, 1)
        args = inputs(137)
        torch.testing.assert_close(
            graph.replay(*args), net(*args), rtol=3e-5, atol=5e-6
        )
        with patch("torch.export.export", side_effect=RuntimeError("invalid program")):
            with self.assertRaises(Unsupported):
                capture_dynamic(net, args, ({2: s},) * 3, fuse_attention=True)
        self.assertEqual(config.fake_tensor_cache_enabled, cache)
        self.assertFalse(export_attention.get())
