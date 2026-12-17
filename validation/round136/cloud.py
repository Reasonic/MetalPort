"""Nine bindings, two independently maintained projects and CPU tensor controls."""

import json
import sys
import traceback
import copy
from pathlib import Path
import torch
import metalport
from metalport.compiler import use_compiler
from metalport.extension_ops import load

ROOT = Path(".cache/round136").resolve()


def gather(x, index):
    b, c, _ = x.shape
    return x.gather(2, index.long().reshape(b, 1, -1).expand(-1, c, -1)).reshape(
        b, c, *index.shape[1:]
    )


def scatter(x, index, n):
    b, c = x.shape[:2]
    return torch.zeros(b, c, n).scatter_add_(
        2, index.long().reshape(b, 1, -1).expand(-1, c, -1), x.reshape(b, c, -1)
    )


def check(module, net, b, n, m, c, s, layers):
    errors = {}

    def compare(name, actual, expected):
        assert actual.is_mps
        y = actual.cpu()
        torch.testing.assert_close(y, expected, rtol=2e-5, atol=2e-5)
        errors[name] = float((y - expected).abs().max())

    def op(key, expected, args, sizes, raw=None):
        name = key
        if net is None:
            name = (
                "farthest_point_sampling" if key == "furthest_point_sampling" else key
            ) + "_wrapper"
            output = [torch.zeros_like(v, device="mps") for v in expected]
            status = getattr(module, name)(
                *sizes, *(args if raw is None else raw), *output
            )
            assert status == (None if key.startswith("three_") else 1)
        else:
            result = getattr(module, key)(*args)
            output = [result] if len(expected) == 1 else result
        for j, (y, ref) in enumerate(zip(output, expected, strict=True)):
            compare(name + (":" + str(j) if len(expected) > 1 else ""), y, ref)

    xyz = torch.rand(b, n, 3) + 0.1
    features = torch.randn(b, c, n)
    fps = torch.zeros(b, m, dtype=torch.int32)
    best = torch.full((b, n), 1e10)
    for i in range(1, m):
        pt = xyz[torch.arange(b), fps[:, i - 1].long()]
        best = torch.minimum(best, (xyz - pt[:, None]).square().sum(-1))
        fps[:, i] = best.argmax(-1)
    centers = gather(xyz.transpose(1, 2), fps).transpose(1, 2).contiguous()
    delta = (xyz[:, None] - centers[:, :, None]).square().sum(-1)
    radius = 0.43
    idx = torch.where(delta < radius**2, torch.arange(n), n).sort(-1).values[:, :, :s]
    idx = torch.where(idx == n, idx[:, :, :1], idx).int()
    X, F, groups_device, G, Y = [
        v.to("mps") for v in (xyz, features, idx, fps, centers)
    ]
    op(
        "furthest_point_sampling",
        [fps],
        (X, m),
        (b, n, m),
        (X, torch.full((b, n), 1e10, device="mps")),
    )
    op("ball_query", [idx], (Y, X, radius, s), (b, n, m, radius, s), (Y, X))
    for key, index, dev in [
        ("gather_points", fps, G),
        ("group_points", idx, groups_device),
    ]:
        r = gather(features, index)
        sizes = (b, c, n, *index.shape[1:])
        op(key, [r], (F, dev), sizes)
        grad = torch.randn_like(r)
        a = grad.to("mps")
        op(key + "_grad", [scatter(grad, index, n)], (a, dev, n), sizes, (a, dev))
    distances, nearest = delta.topk(3, largest=False)
    nearest = nearest.int()
    op("three_nn", [distances, nearest], (Y, X), (b, m, n))
    weight = torch.rand(b, m, 3)
    W, N = weight.to("mps"), nearest.to("mps")
    op(
        "three_interpolate",
        [(gather(features, nearest) * weight[:, None]).sum(-1)],
        (F, N, W),
        (b, c, n, m),
    )
    grad = torch.randn(b, c, m)
    a = grad.to("mps")
    op(
        "three_interpolate_grad",
        [scatter(grad[..., None] * weight[:, None], nearest, n)],
        (a, N, W, n),
        (b, c, m, n),
        (a, N, W),
    )
    if layers:
        sa = net.PointnetSAModule(
            [c, 12, 16], npoint=m, radius=radius, nsample=s
        ).eval()
        fp = net.PointnetFPModule([16 + c, 12, 8]).eval()
        y, z = copy.deepcopy(sa).to("mps")(X, F)
        h = copy.deepcopy(fp).to("mps")(X, y, F, z)
        offsets = gather(xyz.transpose(1, 2), idx) - centers.transpose(1, 2).unsqueeze(
            -1
        )
        pooled = sa.mlps[0](torch.cat((offsets, gather(features, idx)), 1)).amax(-1)
        dist, neighbors = delta.transpose(1, 2).topk(3, largest=False)
        w = 1 / (dist.sqrt() + 1e-8)
        interpolated = (
            gather(pooled, neighbors) * (w / w.sum(-1, keepdim=True))[:, None]
        ).sum(-1)
        out = fp.mlp(torch.cat((interpolated, features), 1).unsqueeze(-1)).squeeze(-1)
        compare("centers", y, centers)
        compare("set_abstraction", z, pooled)
        compare("feature_propagation", h, out)
    return errors


@torch.inference_mode()
def run(name):
    torch.manual_seed(136)
    with use_compiler(), metalport.enable("mps", root=ROOT) as state:
        if name.startswith("pointnet2"):
            from pointnet2_ops import pointnet2_modules as net, pointnet2_utils

            if name == "pointnet2_setup":
                from metalport.placement import project_extension

                module = project_extension(str(ROOT), "pointnet2_ops._ext")
                # The Python modules use the JIT path. Here only compare all
                # exports resolved from the independent package declaration.
                assert set(vars(module)) == set(vars(pointnet2_utils._ext))
            else:
                module = pointnet2_utils._ext
        else:
            net = None
            module = load(
                "pointnet2_batch_cuda",
                [
                    str(p)
                    for p in sorted((ROOT / "openpcdet").glob("*"))
                    if p.suffix in (".cpp", ".cu")
                ],
            )
        assert len(vars(module)) == 9
        results = {}
        for dims in [(1, 64, 9, 3, 5), (2, 97, 13, 7, 8), (2, 257, 21, 5, 12)]:
            results[str(dims)] = check(module, net, *dims, layers=name == "pointnet2")
        return dict(errors=results, counts=dict(state.counts))


if __name__ == "__main__":
    from validation.round136.fetch import inputs

    inputs()
    sys.path.insert(0, str(ROOT))
    rows = {}
    for name in ["pointnet2", "openpcdet", "pointnet2_setup"]:
        try:
            rows[name] = run(name)
        except Exception as exc:
            traceback.print_exc()
            rows[name] = dict(error=str(exc)[:280])
        print(name, rows[name].get("error", "ok"))
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=2) + "\n")
    if any("error" in row for row in rows.values()):
        sys.exit(1)
