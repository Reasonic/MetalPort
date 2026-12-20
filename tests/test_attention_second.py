"""Metal attention Hessian-vector products vs independent FP64 autograd."""

import unittest

import torch

from metalport.compiler.attention import compile_attention
from metalport.runtime import session
from metalport.runtime import Unsupported


def reference(q, k, v, mask, scale, aux, score=None, visible=None):
    ratio = q.size(1) // k.size(1)
    scores = q @ k.repeat_interleave(ratio, 1).transpose(-1, -2) * scale
    if mask is not None:
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, -torch.inf)
        else:
            scores = scores + mask
    if score is not None:
        b, h, i, j = torch.meshgrid(
            *(torch.arange(s) for s in scores.shape), indexing="ij"
        )
        scores = score(scores, b, h, i, j)
        if visible is not None:
            scores = scores.masked_fill(~visible(b, h, i, j), -torch.inf)
    empty = torch.isneginf(scores).all(-1, keepdim=True)
    safe = scores.masked_fill(empty, 0)
    probs = safe.softmax(-1).masked_fill(empty, 0)
    out = probs @ v.repeat_interleave(ratio, 1)
    if aux:
        return out, torch.stack((safe.logsumexp(-1), safe.amax(-1)), -1).masked_fill(
            empty, -torch.inf
        )
    return out


def derivatives(fn, tensors, directions, scale, aux):
    q, k, v, mask = tensors
    xs = [x for x in tensors if x is not None and x.requires_grad]
    result = fn(q, k, v, mask=mask, scale=scale, aux=aux)
    out = result[0] if aux else result
    loss = out.square().sum() * 0.125
    if aux:
        stats = result[1]
        loss = loss + stats.masked_fill(~torch.isfinite(stats), 0).square().sum() * 0.25
    first = torch.autograd.grad(loss, xs, create_graph=True)
    second = torch.autograd.grad(first, xs, grad_outputs=directions)
    return [t.detach().cpu().double() for t in (out, *first, *second)]


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class SecondOrder(unittest.TestCase):
    def test_streaming_long_context_cancellation(self):
        from benchmarks.field.gradients import check

        # A small head width and a long modified-score reduction can
        # accumulate large cancellation errors in the query Hessian.
        cfg = dict(
            b=1,
            h=2,
            g=1,
            m=16,
            n=32767,
            d=1,
            dv=96,
            dtype="float32",
            mode="logdecay",
            bias="none",
            causal=False,
            strided=False,
            aux=True,
            second=True,
            precise_trig=True,
            peak=True,
        )
        errors = check(cfg, 14602550, precise_scores=True)
        self.assertLess(errors["hvp_dq"], 5e-5)

    def test_materialized_dot_cancellation(self):
        # Rounding 1 + 2**-25 before subtracting 1 creates a false tie.
        # Two query heads share the key and an additive bias.
        q = torch.tensor([1.0, 2.0**-25], device="mps").expand(1, 2, 1, 2)
        q = q.requires_grad_()
        k = torch.ones(1, 1, 1, 2, device="mps", requires_grad=True)
        bias = torch.full((1, 1), -1.0, device="mps", requires_grad=True)

        def score(s, b, h, i, j):
            return torch.minimum(s, 0.5 * s)

        fn = compile_attention(score)
        with session("mps", _training=True) as state:
            _, stats = fn(
                q, k, k.detach(), mask=bias, scale=1.0, aux=True, score_backend="native"
            )
            dq, db = torch.autograd.grad(
                stats[..., 1].sum(), (q, bias), create_graph=True
            )
            (cross,) = torch.autograd.grad(dq.sum(), k)
        self.assertEqual(state["compiler/stable_score_dot"], 1)
        self.assertEqual(stats[..., 1].flatten().tolist(), [2.0**-26] * 2)
        self.assertEqual(db.item(), 1.0)
        torch.testing.assert_close(cross, torch.ones_like(k))

    def test_materialized_scores(self):
        from functools import partial

        torch.manual_seed(834256)
        fn = partial(compile_attention(), score_backend="native")
        for mask in (None, torch.randn(1, 3, 1, 17), torch.rand(7, 17) > 0.2):
            inputs = [
                torch.randn(2, 3, 7, 11),
                torch.randn(2, 3, 17, 11),
                torch.randn(2, 3, 17, 5),
                mask,
            ]

            def convert(device, dtype):
                return [
                    t
                    if t is None
                    else t.to(device)
                    if t.dtype == torch.bool
                    else t.to(device=device, dtype=dtype).requires_grad_()
                    for t in inputs
                ]

            cpu = convert("cpu", torch.float64)
            mps = convert("mps", torch.float32)
            direction = [
                torch.randn_like(t) for t in cpu if t is not None and t.requires_grad
            ]
            expected = derivatives(reference, cpu, direction, 0.125, True)
            with session("mps", _training=True):
                actual = derivatives(
                    fn, mps, [t.float().to("mps") for t in direction], 0.125, True
                )
            for x, y in zip(actual, expected, strict=True):
                torch.testing.assert_close(x, y, rtol=1e-4, atol=1e-5)
        q = torch.zeros(1, 1, 4097, 1, device="mps")
        with self.assertRaises(Unsupported):
            fn(q, q, q)
        with self.assertRaises(Unsupported):
            fn(q.half()[:, :, :2], q.half(), q.half())
        with self.assertRaises(Unsupported):
            fn(q, q.expand(1, 2, 4097, 1), q)

    def test_adjacent_inverse_scores(self):
        def score(s, b, h, i, j):
            return s * torch.rsqrt(1.0 + s * s)

        # A single ulp can change the set of edges sharing the peak gradient.
        x = torch.linspace(0.01, 3.0, 256)
        values = torch.stack((x, torch.nextafter(x, x + 1)), dim=1)
        ref = values.requires_grad_()
        mask = values.detach().to("mps").requires_grad_()
        q = torch.zeros(1, 1, len(x), 4, device="mps")
        k = torch.zeros(1, 1, 2, 4, device="mps")
        _, stats = compile_attention(score)(q, k, k, mask=mask, aux=True)
        peak = score(ref, None, None, None, None).amax(-1)
        self.assertTrue(torch.equal(stats[0, 0, :, 1].detach().cpu(), peak.detach()))
        expected = torch.autograd.grad(peak.sum(), ref, create_graph=True)[0]
        actual = torch.autograd.grad(stats[..., 1].sum(), mask, create_graph=True)[0]
        torch.testing.assert_close(actual.cpu(), expected, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), mask)[0].cpu(),
            torch.autograd.grad(expected.sum(), ref)[0],
            atol=3e-6,
            rtol=3e-6,
        )

    def test_mixed_table_directions(self):
        for backend in ("streaming", "native", "compensated"):
            with self.subTest(score_backend=backend):
                self._mixed_table_directions(backend)

    def _mixed_table_directions(self, backend):
        torch.manual_seed(92516)
        indices = torch.randint(-5, 5, (7, 11))
        shapes = [
            (2, 4, 7, 16),
            (2, 2, 11, 16),
            (2, 2, 11, 8),
            (1, 4, 1, 11),
            (5, 4),
            (4,),
        ]
        init = [torch.randn(*shape) * 0.5 for shape in shapes]
        seed = [torch.randn_like(x) for x in init]

        def run(device, train_bias, table_only):
            tensors = [
                t.to(
                    device, torch.float32 if device == "mps" else torch.float64
                ).requires_grad_(i != 3 or train_bias)
                for i, t in enumerate(init)
            ]
            q, k, v, bias, table, gain = tensors
            ids = indices.to(device)

            def score(s, b, h, i, j):
                # Reuse a binding and include mixed derivatives with both
                # the score and a second, independently trainable capture.
                x = s * gain[h] + table[ids[i, j], h]
                return x.tanh() + gain[h] * x.square() * 0.125

            if device == "cpu":
                out, stats = reference(q, k, v, bias, 0.25, True, score)
            else:
                out, stats = compile_attention(score)(
                    q, k, v, mask=bias, aux=True, score_backend=backend
                )
            loss = out.square().sum() + 0.125 * stats.square().sum()
            xs = [t for t in tensors if t.requires_grad]
            first = torch.autograd.grad(loss, xs, create_graph=True)
            vectors = [u.to(t) for t, u in zip(tensors, seed) if t.requires_grad]
            if table_only:
                first, vectors = first[-2:-1], vectors[-2:-1]
            result = torch.autograd.grad(first, xs, grad_outputs=vectors)
            return [x.cpu().double() for x in result]

        for train_bias, table_only in ((False, False), (True, False), (True, True)):
            with self.subTest(train_bias=train_bias, table_only=table_only):
                want = run("cpu", train_bias, table_only)
                got = run("mps", train_bias, table_only)
                for x, y in zip(got, want, strict=True):
                    torch.testing.assert_close(x, y, rtol=5e-5, atol=5e-5)

    def test_modified_scores(self):
        from functools import partial

        torch.manual_seed(84529)
        cpu = [
            torch.randn(*s, dtype=torch.float64, requires_grad=True)
            for s in ((1, 4, 9, 8), (1, 2, 17, 8), (1, 2, 17, 16), (4, 9, 17))
        ]
        gpu = [x.detach().float().to("mps").requires_grad_() for x in cpu]
        vec = [torch.randn_like(t) for t in cpu]

        def visible(b, h, i, j):
            return j < i

        for score in (
            lambda s, b, h, i, j: 2.0 * torch.tanh(s / 2.0),
            lambda s, b, h, i, j: torch.sigmoid(s) * s + torch.sin(s),
            lambda s, b, h, i, j: torch.where(i == j + 1, s.square(), s.cos()),
            lambda s, b, h, i, j: torch.nn.functional.elu(s).clamp(-0.8, 1.2),
            lambda s, b, h, i, j: s / (1.0 + s.square()),
        ):
            with self.subTest(line=score.__code__.co_firstlineno):
                ref = partial(reference, score=score, visible=visible)
                target = derivatives(ref, cpu, vec, 0.17, True)
                with session("mps", _training=True):
                    actual = derivatives(
                        compile_attention(score, visible),
                        gpu,
                        [t.float().to("mps") for t in vec],
                        0.17,
                        True,
                    )
                for x, y in zip(actual, target, strict=True):
                    torch.testing.assert_close(x, y, rtol=5e-5, atol=5e-5)

    def test_second(self):
        torch.manual_seed(84528)
        for kind in ("none", "bool", "bias", "ties", "single", "shared"):
            with (
                self.subTest(kind=kind),
                torch.autograd.grad_mode.set_multithreading_enabled(False),
                session("mps", _training=True) as counts,
            ):
                q = torch.randn(2, 4, 7, 16)
                k = torch.randn(2, 2, 19, 16)
                v = torch.randn(2, 2, 19, 8)
                mask = None
                if kind in ("bool", "single"):
                    mask = torch.rand(2, 1, 7, 19) > 0.3
                    if kind == "single":
                        mask.fill_(False)
                        mask[..., 3] = True
                    mask[..., 0, :] = False
                elif kind == "bias":
                    mask = torch.randn(1, 4, 7, 19)
                    mask[..., 0, :] = -torch.inf
                elif kind == "ties":
                    q.zero_()
                elif kind == "shared":
                    mask = torch.randn(7, 1)

                def make(x, device):
                    if x is None or x.dtype == torch.bool:
                        return x.to(device) if x is not None else None
                    dtype = torch.float64 if device == "cpu" else torch.float32
                    return x.to(device, dtype).requires_grad_()

                gpu, cpu = [
                    [make(t, device) for t in (q, k, v, mask)]
                    for device in ("mps", "cpu")
                ]
                vec = [
                    torch.randn_like(t)
                    for t in cpu
                    if t is not None and t.requires_grad
                ]
                aux = kind != "none"
                target = derivatives(reference, cpu, vec, 0.17, aux)
                actual = derivatives(
                    compile_attention(),
                    gpu,
                    [t.float().to("mps") for t in vec],
                    0.17,
                    aux,
                )
                self.assertEqual(counts["compiler/attention_double_backward"], 1)
                for x, y in zip(actual, target, strict=True):
                    torch.testing.assert_close(x, y, rtol=3e-5, atol=3e-5)
