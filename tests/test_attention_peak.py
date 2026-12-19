"""Maximum-score derivatives on the compiled Metal training path."""

import unittest

import torch

from metalport.compiler import compile_attention
from metalport.compiler.attention import flex_attention
from metalport.runtime import session


@unittest.skipUnless(torch.backends.mps.is_available(), "MPS required")
class PeakGradient(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3719)

    def test_equal_maxima(self):
        # Check an exact tie across split boundaries and a fully masked row.
        for n in (1, 129, 1025):
            q = torch.zeros(2, 4, 3, 7, device="mps", requires_grad=True)
            k = torch.randn(2, 2, n, 7, device="mps", requires_grad=True)
            v = torch.randn(2, 2, n, 3, device="mps", requires_grad=True)
            mask = torch.zeros(3, n, device="mps")
            mask[0].fill_(-torch.inf)
            mask[1, 1::2] = -torch.inf
            mask.requires_grad_()
            _, stats = compile_attention()(q, k, v, mask=mask, scale=1.0, aux=True)
            self.assertTrue(stats[:, :, 0, 1].isneginf().all())
            got = torch.autograd.grad(stats[..., 1].sum(), (q, k, v, mask))
            ties = torch.isfinite(mask).float()
            share = ties / ties.sum(-1, keepdim=True).clamp_min(1)
            expected = (
                share @ k.repeat_interleave(2, 1),
                torch.zeros_like(k),
                torch.zeros_like(v),
                8 * share,
            )
            for a, e in zip(got, expected, strict=True):
                torch.testing.assert_close(a, e, rtol=1e-5, atol=1e-6)

    def test_aux_request(self):
        from torch.nn.attention.flex_attention import AuxRequest

        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            raw = [
                torch.randn(1, h, n, d).to(dtype)
                for h, n, d in [(4, 6, 19), (2, 37, 19), (2, 37, 17)]
            ]
            q, k, v = inputs = [t.to("mps").requires_grad_() for t in raw]
            with (
                torch.autograd.grad_mode.set_multithreading_enabled(False),
                session("mps", _training=True) as counts,
            ):
                out, aux = flex_attention(
                    q,
                    k,
                    v,
                    enable_gqa=True,
                    return_aux=AuxRequest(lse=True, max_scores=True),
                )
                loss = out.float().sum() + aux.lse.sum() - 0.75 * aux.max_scores.sum()
                got = torch.autograd.grad(loss, inputs)
                self.assertEqual(counts["compiler/attention_peak_backward"], 1)
            x, y, z = ref = [u.double().requires_grad_() for u in raw]
            scores = x @ y.repeat_interleave(2, 1).mT / 19**0.5
            expected = torch.autograd.grad(
                (scores.softmax(-1) @ z.repeat_interleave(2, 1)).sum()
                + scores.logsumexp(-1).sum()
                - 0.75 * scores.amax(-1).sum(),
                ref,
            )
            for a, e in zip(got, expected, strict=True):
                torch.testing.assert_close(
                    a.cpu(),
                    e.to(dtype),
                    rtol=max(2e-5, torch.finfo(dtype).eps),
                    atol=2e-5,
                )

    def test_tied_idx_and_mask(self):
        # Two identical per-head maxima at different indices have distinct
        # derivatives. Check score parameters, dense bias, Q/K and V together.
        table = torch.nn.Parameter(torch.zeros(7, 2, device="mps"))
        q, k, v = [
            torch.zeros(2, h, n, 8, device="mps", requires_grad=True)
            for h, n in ((2, 5), (1, 13), (1, 13))
        ]
        with torch.no_grad():
            k.normal_()
            v.normal_()
            table[1].fill_(4)
            table[3].fill_(4)
        mask = torch.zeros(1, 1, 5, 13, device="mps", requires_grad=True)

        def score(s, b, h, i, j):
            return s + table[(j + i) % 7, h]

        op = compile_attention(score, lambda b, h, i, j: i + j >= 2)
        out, stats = op(q, k, v, mask=mask, aux=True)
        inputs = (q, k, v, table, mask)
        got = torch.autograd.grad(
            out.sum() + stats[..., 0].sum() + stats[..., 1].sum(), inputs
        )
        x, y, z, t, m = vars_ = [
            u.detach().cpu().double().requires_grad_() for u in inputs
        ]
        offsets = torch.arange(5)[:, None] + torch.arange(13)
        scores = (x @ y.mT) / 8**0.5 + m + t[offsets % 7].permute(2, 0, 1)
        scores = scores.masked_fill(offsets < 2, -torch.inf)
        loss = (
            (scores.softmax(-1) @ z).sum()
            + scores.logsumexp(-1).sum()
            + scores.amax(-1).sum()
        )
        expected = torch.autograd.grad(loss, vars_)
        for a, e in zip(got, expected, strict=True):
            torch.testing.assert_close(a.cpu().double(), e, rtol=3e-5, atol=2e-5)

    def test_trig_near_extrema(self):
        # Neighboring logits can round to the same FP32 extremum. Use a
        # double trigonometric reference at the actual input precision.
        x = torch.tensor([0, 0.00012, -0.00019, 0.00028, -0.00037], dtype=torch.float32)
        for fn, center in ((torch.sin, torch.pi / 2), (torch.cos, 0.0)):
            values = (x + center).reshape(1, 1, -1, 1)
            keys = values.to("mps").requires_grad_()
            q = torch.ones(1, 1, 2, 1, device="mps")

            def score(s, b, h, i, j):
                return fn(s)

            ref = values.double().requires_grad_()
            (expected,) = torch.autograd.grad(2 * fn(ref).float().amax(), ref)
            for native in (False, True):
                with self.subTest(fn=fn, native=native):
                    _, aux = compile_attention(score)(
                        q,
                        keys,
                        keys.detach(),
                        aux=True,
                        score_backend="native" if native else "streaming",
                    )
                    (got,) = torch.autograd.grad(aux[..., 1].sum(), keys)
                    torch.testing.assert_close(
                        got.cpu().double(), expected, rtol=2e-5, atol=2e-7
                    )
