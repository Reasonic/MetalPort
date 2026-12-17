"""All Pointcept pointops exports. Invoke gradient bindings in inference mode."""

import json
import sys
import importlib
from pathlib import Path
import torch
import metalport
from metalport.compiler import use_compiler

ROOT = Path(".cache/round137/Pointcept/libs/pointops").resolve()


class Context:
    def save_for_backward(self, *args):
        self.saved_tensors = args


def run(n, m):
    torch.manual_seed(137 + n)
    errors = {}

    def compare(name, y, ref):
        assert y.is_mps
        diff = (y.cpu() - ref).abs().max().item()
        errors[name] = max(errors.get(name, 0), diff)
        torch.testing.assert_close(y.cpu(), ref.detach(), rtol=2e-5, atol=2e-5)

    def gpu(x):
        return x.detach().to("mps") if torch.is_tensor(x) else x

    def pair(module, cls, args, which, control):
        print(cls, flush=True)
        op = getattr(importlib.import_module("pointops." + module), cls)
        ctx = Context()
        out = op.forward(ctx, *map(gpu, args))
        with torch.inference_mode(False), torch.enable_grad():
            inputs = [
                x.clone().requires_grad_(i in which) if torch.is_tensor(x) else x
                for i, x in enumerate(args)
            ]
            ref = control(*inputs)
            dy = torch.randn_like(ref)
            targets = torch.autograd.grad(ref, [inputs[i] for i in which], dy)
        compare(cls, out, ref)
        grads = op.backward(ctx, gpu(dy))
        if cls == "AttentionRelationStep":
            # Upstream returns None for the computed weight gradient. Verify that
            # buffer too by invoking the exported binding directly.
            q, k, w, t, r = ctx.saved_tensors
            gq, gk, gw = map(torch.zeros_like, (q, k, w))
            m._C.attention_relation_step_backward_cuda(
                len(t), *q.shape[1:], q, gq, k, gk, w, gw, t.int(), r.int(), gpu(dy)
            )
            assert grads[2] is None
            grads = (*grads[:2], gw)
        for i, t in zip(which, targets, strict=True):
            compare(cls + "_grad", grads[i], t)

    xyz = torch.rand(n, 3)
    centers = torch.rand(7, 3)
    offset = torch.tensor([n], dtype=torch.int32)
    dest = torch.tensor([7], dtype=torch.int32)
    idx = torch.randint(n, (n, 4), dtype=torch.int32)
    a, b = torch.randn(2, n, 8)
    d = (centers[:, None] - xyz).square().sum(-1).sqrt()
    order = d.argsort(-1)[:, :4]
    distances = d.gather(1, order)
    args = list(map(gpu, (xyz, offset, centers, dest)))
    out, dist = m.knn_query(4, *args)
    compare("knn", out, order.int())
    compare("distance", dist, distances)
    out, dist = m.random_ball_query(4, 2.0, 0.0, *args)
    ranks = out.cpu().long()
    assert (
        ranks.min() >= 0
        and ranks.max() < n
        and (ranks.sort(1).values.diff(dim=1) > 0).all()
    )
    compare("random_ball", dist, d.gather(1, ranks))
    # One unique hit and three padded entries. No ordering assumption on ties.
    out, dist = m.ball_query(4, 0.0001, 0.0, gpu(xyz), gpu(offset))
    expected = torch.full((n, 4), -1, dtype=torch.int32)
    expected[:, 0] = torch.arange(n)
    compare("ball", out, expected)
    compare("ball_distance", dist, (expected < 0).float() * 1e5)
    best = torch.full((n,), 1e10)
    ids = torch.zeros(7, dtype=torch.int32)
    for i in range(1, 7):
        best = torch.minimum(best, (xyz - xyz[ids[i - 1]]).square().sum(-1))
        ids[i] = best.argmax()
    compare(
        "sampling", m.farthest_point_sampling(gpu(xyz), gpu(offset), gpu(dest)), ids
    )
    pair("grouping", "Grouping", [a, idx], [0], lambda x, i: x[i.long()])
    pair(
        "subtraction",
        "Subtraction",
        [a, b, idx],
        [0, 1],
        lambda x, y, i: x[:, None] - y[i.long()],
    )
    pair(
        "aggregation",
        "Aggregation",
        [a, torch.randn(n, 4, 8), torch.randn(n, 4, 2), idx],
        [0, 1, 2],
        lambda x, p, w, i: ((x[i.long()] + p) * w.repeat(1, 1, 4)).sum(1),
    )

    def interpolate(x, y, f, *args):
        dist = (y[:, None] - x).square().sum(-1).sqrt()
        vals, indices = dist.topk(4, largest=False)
        w = (vals + 1e-8).reciprocal()
        return (f[indices] * (w / w.sum(1, keepdim=True))[:, :, None]).sum(1)

    pair(
        "interpolation",
        "Interpolation",
        [xyz, centers, a, offset, dest, 4],
        [2],
        interpolate,
    )
    q, k = torch.randn(2, n, 2, 4)
    t, r = torch.randint(n, (2, n + 4))
    pair(
        "attention",
        "AttentionRelationStep",
        [q, k, torch.randn(4), t, r],
        [0, 1, 2],
        lambda x, y, w, i, j: (x[i] * y[j] * w).sum(-1),
    )
    pair(
        "attention",
        "AttentionFusionStep",
        [torch.randn(n + 4, 2), k, t, r],
        [0, 1],
        lambda w, v, i, j: torch.zeros_like(v).index_add(0, i, w[:, :, None] * v[j]),
    )
    return errors


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    with (
        use_compiler(),
        metalport.enable("mps", root=ROOT, placement=sys.argv[2]) as state,
        torch.inference_mode(),
    ):
        import pointops

        rows = {n: run(n, pointops) for n in (17, 33, 79)}
        launches = state.counts["compiler/llvm_metal"]
        assert launches == 54, launches
        Path(sys.argv[1]).write_text(
            json.dumps(dict(rows=rows, launches=launches), indent=2) + "\n"
        )
