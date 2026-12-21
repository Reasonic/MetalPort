import unittest
from unittest.mock import patch
import torch
from metalport.runtime import Unsupported
from metalport.window_cache import WindowCache
from metalport.routed_scores import ranked_scores, training_attention
from metalport import routed_scores


@unittest.skipUnless(torch.backends.mps.is_available(), "MPS")
class WindowRoutes(unittest.TestCase):
    @torch.inference_mode()
    def test_window(self):
        for paired in (True, False):
            g = WindowCache(2, 2, 12, 5)
            records = [[], []]
            for n in range(18):
                rows = [0] if n % 3 == 0 else [1, 0]
                pos = [len(records[i]) for i in rows]
                key, val = torch.randn(2, len(rows), 2, 12, device="mps")
                t = (
                    torch.tensor(pos, device="mps")[:, None]
                    * torch.arange(4, device="mps")[None].float()
                )
                c, s = t.cos(), t.sin()
                g.append(rows, pos, key, val, cos=c, sin=s, interleaved=paired)
                for j, i in enumerate(rows):
                    x = key[j, :, :8].cpu()
                    y = (
                        x.reshape(2, 4, 2)
                        if paired
                        else x.reshape(2, 2, 4).transpose(1, 2)
                    )
                    z = torch.view_as_complex(y.contiguous()) * torch.complex(
                        c[j].cpu(), s[j].cpu()
                    )
                    u = torch.view_as_real(z)
                    k = torch.cat(
                        (
                            (u if paired else u.transpose(1, 2)).reshape(2, 8),
                            key[j, :, 8:].cpu(),
                        ),
                        -1,
                    )
                    records[i].append(torch.stack((k, val[j].cpu())))
                    p, a, b = g.read(i)
                    self.assertEqual(
                        p.tolist(), list(range(max(0, pos[j] - 4), pos[j] + 1))
                    )
                    expected = torch.stack(records[i][-5:], 2)
                    torch.testing.assert_close(torch.stack((a, b)).cpu(), expected)
                    q = key[j, :, None].cpu()
                    torch.testing.assert_close(
                        ((q.to("mps") @ a.transpose(1, 2)).softmax(-1) @ b).cpu(),
                        (q @ expected[0].transpose(1, 2)).softmax(-1) @ expected[1],
                        rtol=1e-4,
                        atol=3e-6,
                    )
            state = g.bank.clone()
            copy = g.select_rows([1, 0, 1])
            copy.append([0], [g.lengths[1]], key[:1], val[:1])
            self.assertTrue(torch.equal(g.read(1)[1], copy.read(2)[1]))
            for rows, pos in (([0, 0], [18, 18]), ([1, 2], [12, 0]), ([0, 1], [18, 4])):
                with self.assertRaises(Unsupported):
                    g.append(rows, pos, key, val)
            self.assertTrue(torch.equal(state, g.bank))

    @torch.inference_mode()
    def test_ties_and_empty(self):
        x = torch.tensor(
            [
                [3.0, 3.0, 3.0, 1.0, 2.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 2.0, 4.0, 4.0, 3.0],
            ]
        )
        m = torch.tensor(
            [[1, 0, 1, 1, 1], [0, 0, 0, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool
        )
        for width in (0, 1, 3, 5):
            ids, p, l = ranked_scores(x.to("mps"), m.to("mps"), width)
            for i, row in enumerate(x):
                order = sorted(
                    [j for j in range(5) if m[i, j]], key=lambda j: -float(row[j])
                )[:width]
                self.assertEqual(ids[i].tolist(), order + [-1] * (width - len(order)))
                v = row[order].double()
                torch.testing.assert_close(
                    p[i].cpu(),
                    torch.nn.functional.pad(
                        v.softmax(-1).float(), (0, width - len(order))
                    ),
                )
                torch.testing.assert_close(l[i].cpu(), v.logsumexp(0).float())

    def test_double_backward(self):
        torch.manual_seed(123)
        for n in (1, 17, 65):
            src = [torch.randn(1, 2, t, 8) for t in (5, n, n)]
            g = torch.Generator(device="mps").manual_seed(1994)
            mask = torch.rand((1, 2, 5, n), generator=g, device="mps") >= 0.25

            def evaluate(device):
                a, b, c = [
                    x.to(
                        device=device,
                        dtype=torch.float64 if device == "cpu" else torch.float32,
                    ).requires_grad_()
                    for x in src
                ]
                if device == "cpu":
                    y = (
                        ((a @ b.transpose(-1, -2)) / 8**0.5).softmax(-1)
                        * mask.cpu()
                        / 0.75
                    ) @ c
                else:
                    y = training_attention(
                        a, b, c, dropout=0.25, generator=g.manual_seed(1994)
                    )
                first = torch.autograd.grad(y.sin().sum(), (a, b, c), create_graph=True)
                second = torch.autograd.grad(
                    sum(t.square().sum() for t in first), (a, b, c)
                )
                return [x.detach().cpu().float() for x in (y, *first, *second)]

            with patch.object(
                routed_scores, "_library", wraps=routed_scores._library
            ) as lib:
                for x, y in zip(evaluate("mps"), evaluate("cpu")):
                    torch.testing.assert_close(x, y, atol=3e-5, rtol=5e-5)
                self.assertGreaterEqual(lib.call_count, 2)
