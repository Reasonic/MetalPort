"""Operation-order replay, storage checks and preflight failures."""

import unittest

import torch
from metalport.graph import CUDAGraph, capture_with_backend, graph
from metalport.runtime import Unsupported


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class OrderedReplay(unittest.TestCase):
    @torch.inference_mode()
    def test_inputs_and_alias(self):
        calls = []
        x = torch.rand(3, 11, device="mps")

        def forward():
            calls.append(1)
            a, b, c = x.split((4, 4, 3), 1)
            y = torch.erf(a) + torch.log1p(b)
            return y, y[:, 1:], c.sin()

        g, (y, view, z) = capture_with_backend("aten", forward)
        for _ in range(4):
            x.uniform_()
            g.replay()
            self.assertEqual(view.untyped_storage().data_ptr(), y.data_ptr())
            self.assertTrue(
                torch.equal(y, torch.erf(x[:, :4]) + torch.log1p(x[:, 4:8]))
            )
            self.assertTrue(torch.equal(view, y[:, 1:]))
            self.assertTrue(torch.equal(z, x[:, 8:].sin()))
        self.assertEqual(calls, [1])

    @torch.inference_mode()
    def test_addmm(self):
        for dtype in (torch.float16, torch.bfloat16):
            a, b, c = [
                torch.randn(shape, dtype=dtype, device="mps")
                for shape in [(128,), (1, 64), (64, 128)]
            ]
            g, out = capture_with_backend("aten", torch.addmm, a, b, c)
            for _ in range(4):
                b.normal_()
                g.replay()
                self.assertTrue(torch.equal(out, torch.addmm(a, b, c)))

    @torch.inference_mode()
    def test_written_inputs_and_intermediates(self):
        x = torch.zeros(4, device="mps")
        g = CUDAGraph(backend="aten")
        with graph(g):
            x.add_(1.0)
            y = x.sin()
            z = y.cos()
        for i in range(1, 4):
            g.replay()
            self.assertTrue(torch.equal(x, torch.full_like(x, i)))
            self.assertTrue(torch.equal(y, x.sin()))
            self.assertTrue(torch.equal(z, y.cos()))
        g.reset()
        with graph(g):
            x.mul_(2.0)
        g.replay()
        self.assertTrue(torch.equal(x, torch.full_like(x, 6)))

    @torch.inference_mode()
    def test_gather_preflight(self):
        table = torch.tensor([[1, 2, 3, 0]], device="mps")
        positions = torch.tensor([[1, 0]], device="mps")
        weight = torch.randn(4, 5, device="mps")
        state = torch.zeros(1, device="mps")

        def step():
            state.add_(1.0)
            ids = torch.gather(table.expand(1, -1), 1, positions)
            return torch.nn.functional.embedding(ids.expand(2, -1), weight)

        g, y = capture_with_backend("aten", step)
        for i in range(3):
            positions[0, 0] = i
            g.replay()
            self.assertTrue(
                torch.equal(y, weight[table.gather(1, positions)].expand(2, -1, -1))
            )
        for t in (table, positions):
            before = t.clone()
            t[0, 0] = 4
            with self.assertRaises(Unsupported):
                g.replay()
            self.assertEqual(state.item(), 3.0)
            t.copy_(before)

    @torch.inference_mode()
    def test_ranges(self):
        ids = torch.tensor([[0, 1, 2, 3]], device="mps")
        weight = torch.randn(6, 8, device="mps")

        def embed(w):
            valid = (ids != 0).int()
            pos = (valid.cumsum(1) * valid).long() + 1
            return torch.nn.functional.embedding(pos, w)

        g, y = capture_with_backend("aten", embed, weight)
        for val in (0, 2):
            ids.fill_(val)
            g.replay()
            self.assertTrue(torch.equal(y, embed(weight)))
        with self.assertRaises(Unsupported):
            capture_with_backend("aten", embed, weight[:4].clone())

    @torch.inference_mode()
    def test_random_state(self):
        x = torch.ones(32, device="mps")
        ids = torch.tensor([0], device="mps")
        weight = torch.ones(4, 2, device="mps")

        def step():
            return (
                torch.rand_like(x),
                torch.randn(32, device="mps"),
                torch.nn.functional.embedding(ids, weight),
            )

        start = torch.mps.get_rng_state()
        g, (a, b, _) = capture_with_backend("aten", step)
        self.assertTrue(torch.equal(start, torch.mps.get_rng_state()))
        g.replay()
        torch.mps.set_rng_state(start)
        self.assertTrue(torch.equal(a, torch.rand_like(x)))
        self.assertTrue(torch.equal(b, torch.randn(32, device="mps")))
        ids.fill_(5)
        before = torch.mps.get_rng_state()
        with self.assertRaises(Unsupported):
            g.replay()
        self.assertTrue(torch.equal(before, torch.mps.get_rng_state()))
        ids.zero_()
        g.manual_seed(272)
        g.replay()
        u, v = a.clone(), b.clone()
        g.replay()
        self.assertFalse(torch.equal(a, u))
        g.manual_seed(272)
        g.replay()
        self.assertTrue(torch.equal(a, u) and torch.equal(b, v))
        self.assertTrue(torch.equal(before, torch.mps.get_rng_state()))

    @torch.inference_mode()
    def test_rejections(self):
        x = torch.randn(3, 7, device="mps")
        with self.assertRaises(Unsupported):
            capture_with_backend("aten", torch.rand_like, x.half())
        with self.assertRaises(Unsupported):
            capture_with_backend("aten", torch.sin, x.cpu())
        with self.assertRaises(Unsupported):
            CUDAGraph(backend="unknown")
        g, _ = capture_with_backend("aten", torch.sin, x)
        x.transpose_(0, 1)
        with self.assertRaises(Unsupported):
            g.replay()

    @torch.inference_mode()
    def test_attention_precision(self):
        from metalport.sdpa_layout import fp32_sdpa

        sdpa = torch.nn.functional.scaled_dot_product_attention
        for dtype in (torch.float16, torch.bfloat16):
            q = torch.full((1, 2, 1, 64), 900, device="mps", dtype=dtype)
            k = torch.full((1, 2, 17, 64), 64, device="mps", dtype=dtype)
            v = torch.randn_like(k)
            mask = torch.zeros(1, 1, 1, 17, device="mps", dtype=dtype)
            mask[..., 10:] = -torch.inf
            with fp32_sdpa():
                g, out = capture_with_backend("aten", sdpa, q, k, v, attn_mask=mask)
            self.assertEqual(g.pool().scratch_bytes, 0)
            for _ in range(3):
                v.normal_()
                expected = sdpa(
                    q.float(), k.float(), v.float(), attn_mask=mask.float()
                ).to(dtype)
                g.replay()
                self.assertTrue(torch.isfinite(out).all())
                self.assertTrue(torch.equal(out, expected))
