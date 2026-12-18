"""Gradients of indexed score tables must be computed by the fused path."""

import unittest

import torch

from metalport.compiler.attention import compile_attention, flex_attention
from metalport.runtime import Unsupported, session


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class ScoreGradient(unittest.TestCase):
    def test_training(self):
        torch.manual_seed(9752)
        for precision in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=precision):
                b, h, m, n = 2, 4, 11, 17
                shapes = (
                    (b, h, m, 16),
                    (b, 2, n, 16),
                    (b, 2, n, 8),
                    (1, h, 1, n),
                    (h + 2,),
                    (n + 1, m + 4),
                    (b, h, m, n),
                )
                x = [
                    torch.randn(
                        shape,
                        device="mps",
                        dtype=precision if j != 3 else torch.float32,
                    ).requires_grad_()
                    for j, shape in enumerate(shapes)
                ]
                y = [a.detach().cpu().float().requires_grad_() for a in x]
                q, k, v, bias, scale, table, dense = x

                def score(s, b, h, i, j):
                    return (
                        torch.tanh(s * scale[h] + table[j, i])
                        + dense[b, h, i, j] * scale[h]
                    )

                with session("mps", _training=True) as counts:
                    out, stats = compile_attention(score)(q, k, v, mask=bias, aux=True)
                    dy = torch.randn_like(out)
                    (out.float() * dy.float()).sum().add(
                        stats[..., 0].sum() * 0.25
                    ).backward()
                    self.assertEqual(counts["compiler/attention_autograd"], 1)
                q, k, v, bias, scale, table, dense = y
                logits = q @ k.repeat_interleave(2, 1).mT / 4 + bias
                factor = scale[:h][None, :, None, None]
                logits = torch.tanh(logits * factor + table[:n, :m].mT) + dense * factor
                wanted = logits.softmax(-1) @ v.repeat_interleave(2, 1)
                (
                    (wanted * dy.cpu().float()).sum()
                    + 0.25 * logits.logsumexp(-1).sum()
                ).backward()
                for left, right in zip(x, y, strict=True):
                    torch.testing.assert_close(
                        left.grad.cpu().float(),
                        right.grad.to(left.dtype).float(),
                        rtol=2e-5 if left.dtype == torch.float32 else 8e-3,
                        atol=4e-5,
                    )

    def test_parameter(self):
        class Score(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = torch.nn.Parameter(torch.randn(4, 17, device="mps"))

            def forward(self, s, b, h, i, j):
                return s + self.bias[h, j]

        fn = Score()
        torch.manual_seed(7417)
        q, k, v = [torch.randn(2, 4, 17, 8, device="mps") for _ in range(3)]
        y = flex_attention(q, k, v, score_mod=fn)
        y.sum().backward()
        table = fn.bias.detach().cpu().requires_grad_()
        ref = ((q.cpu() @ k.cpu().mT) * 8**-0.5 + table[:, None, :]).softmax(
            -1
        ) @ v.cpu()
        ref.sum().backward()
        torch.testing.assert_close(fn.bias.grad.cpu(), table.grad, atol=3e-5, rtol=3e-5)

    def test_closure_parameter(self):
        table = torch.nn.Parameter(torch.randn(4, device="mps"))
        x = torch.randn(1, 1, 4, 16, device="mps")
        op = compile_attention(lambda s, b, h, i, j: s + table[j] + table[i])
        y = op(x, x, x)
        y.sum().backward()
        r = x.cpu()
        t = table.detach().cpu().requires_grad_()
        ref = (r @ r.mT / 4 + t[None, :] + t[:, None]).softmax(-1) @ r
        ref.sum().backward()
        torch.testing.assert_close(table.grad.cpu(), t.grad, atol=3e-5, rtol=3e-5)

    def test_frozen_and_mutation(self):
        t = torch.randn(4, device="mps", requires_grad=True)
        x = torch.randn(1, 1, 4, 16, device="mps")
        op = compile_attention(lambda s, b, h, i, j: s + t[j])
        y = op(x, x, x)
        with torch.no_grad():
            t.add_(1)
        with self.assertRaisesRegex(RuntimeError, "modified"):
            y.sum().backward()
        t.requires_grad_(False)
        with self.assertRaises(Unsupported):
            op(x, x, x)
        t.requires_grad_(True)
        with self.assertRaises(Unsupported):
            compile_attention(None, lambda b, h, i, j: t[j] > 0)

    def test_relative(self):
        torch.manual_seed(651)
        for length in (7, 129, 311):
            with self.subTest(length=length):
                q, k, v = [
                    torch.randn(2, 2, n, 8, device="mps", requires_grad=True)
                    for n in (7, length, length)
                ]
                table = torch.randn(2, length + 8, device="mps", requires_grad=True)

                def score(s, b, h, i, j):
                    return torch.tanh(s + table[h, j - i]) + table[h, 0]

                y = compile_attention(
                    score, lambda b, h, i, j: (i != 3) & (j % 3 != 0)
                )(q, k, v)
                dy = torch.randn_like(y)
                y.backward(dy)
                a, c, d, t = [
                    x.detach().cpu().requires_grad_() for x in (q, k, v, table)
                ]
                i = torch.arange(7)[:, None]
                j = torch.arange(length)
                scores = (
                    torch.tanh(a @ c.mT * 8**-0.5 + t[:, j - i]) + t[:, 0, None, None]
                )
                probs = (
                    scores.masked_fill(j % 3 == 0, -torch.inf)
                    .softmax(-1)
                    .masked_fill(i == 3, 0)
                )
                ref = probs @ d
                ref.backward(dy.cpu())
                for x, expected in zip((q, k, v, table), (a, c, d, t), strict=True):
                    torch.testing.assert_close(
                        x.grad.cpu(), expected.grad, atol=4e-5, rtol=3e-5
                    )

    def test_invalid_index(self):
        x = torch.randn(1, 1, 4, 16, device="mps")
        table = torch.randn(4, device="mps", requires_grad=True)
        with self.assertRaisesRegex(Unsupported, "index"):
            compile_attention(lambda s, b, h, i, j: s + table[j + 1])(x, x, x)
        self.assertIsNone(table.grad)

    def test_saturated_row(self):
        torch.manual_seed(387)
        for keys in (17, 257):
            q = torch.randn(2, 3, 7, 64, device="mps", requires_grad=True)
            k = torch.randn(2, 3, keys, 64, device="mps", requires_grad=True)
            v = (torch.randn(2, 3, keys, 113, device="mps") * 1000).requires_grad_()
            table = torch.zeros(keys, device="mps", requires_grad=True)
            bias = torch.full((keys,), -torch.inf, device="mps")
            bias[-1] = 0.0
            bias.requires_grad_()
            y = compile_attention(lambda s, b, h, i, j: s + table[j])(
                q, k, v, mask=bias
            )
            y.backward(torch.randn_like(y))
            for tensor in (q, k, table, bias):
                self.assertFalse(tensor.grad.count_nonzero())

    def test_broadcast_mask_gradient(self):
        torch.manual_seed(7719)
        for shape in ((), (1,), (7, 1), (2, 1, 7, 1), (11,)):
            q, k, v = [
                torch.randn(2, 3, n, 8, device="mps", requires_grad=True)
                for n in (7, 11, 11)
            ]
            bias = torch.randn(shape, device="mps", requires_grad=True)
            result = compile_attention(lambda s, b, h, i, j: torch.tanh(s))(
                q, k, v, mask=bias
            )
            result.sum().backward()
            a, c, d, m = [
                t.detach().float().cpu().requires_grad_() for t in (q, k, v, bias)
            ]
            expected = (a @ c.mT * 8**-0.5 + m).tanh().softmax(-1) @ d
            expected.sum().backward()
            torch.testing.assert_close(result.cpu(), expected, rtol=2e-5, atol=2e-5)
            torch.testing.assert_close(bias.grad.cpu(), m.grad, rtol=2e-5, atol=2e-5)
