"""Exercise original project imports and CUDA wrappers with independent controls."""

import importlib
import json
import sys
import traceback
from pathlib import Path
import torch
import metalport
from metalport.compiler import use_compiler

ROOT = Path(".cache/round137").resolve()


def mps(x):
    return x.to("mps")


def check(y, z):
    assert y.is_mps
    torch.testing.assert_close(y.cpu(), z, rtol=1e-5, atol=1e-5)
    return (y.cpu() - z).abs().max().item()


def evaluate(m, suffix, n):
    torch.manual_seed(137 + n)
    xyz = torch.rand(2, n, 3) + 0.1
    centers = xyz[:, ::4].contiguous()
    feat = torch.randn(2, 7, n)
    ids = torch.randint(n, (2, 9), dtype=torch.int32)
    if suffix.endswith("bev_pool_v2.bev_pool"):
        depth = torch.rand(n)
        features = torch.randn(n, 7)
        rd, rf = torch.randperm(n), torch.randperm(n)
        rb = torch.randint(12, (n,)).sort().values
        lengths = rb.unique_consecutive(return_counts=True)[1]
        starts = lengths.cumsum(0) - lengths
        expected = torch.zeros(12, 7).index_add_(0, rb, depth[rd, None] * features[rf])
        shape = (1, 2, 2, 3, 7)
        y = m.bev_pool_v2(
            mps(depth.view(1, 1, 1, 1, n)),
            mps(features.view(1, 1, 1, n, 7)),
            mps(rd),
            mps(rf),
            mps(rb),
            shape,
            mps(starts),
            mps(lengths),
        )
        return check(y, expected.view(shape).permute(0, 4, 1, 2, 3))
    if suffix.endswith("bev_pool"):
        x = torch.randn(n, 7)
        coords = torch.stack([torch.randint(k, (n,)) for k in (3, 5, 2, 2)], -1)
        expected = torch.zeros(2, 2, 3, 5, 7)
        for row, (h, w, d, b) in zip(x, coords):
            expected[b, d, h, w] += row
        return check(
            m.bev_pool(mps(x), mps(coords), 2, 2, 3, 5), expected.permute(0, 4, 1, 2, 3)
        )
    if suffix.endswith("gather_points"):
        return check(
            m.gather_points(mps(feat), mps(ids)),
            feat.gather(2, ids.long()[:, None].expand(-1, 7, -1)),
        )
    if suffix.endswith("ball_query"):
        dist = (xyz[:, None] - centers[:, :, None]).square().sum(-1)
        indices = torch.zeros(2, len(centers[0]), 5, dtype=torch.int32)
        for batch in range(2):
            for i, row in enumerate(dist[batch]):
                near = torch.where(row < 0.25)[0][:5]
                indices[batch, i] = near[0]
                indices[batch, i, : len(near)] = near.int()
        return check(m.ball_query(0.0, 0.5, 5, mps(xyz), mps(centers)), indices)
    if suffix.endswith("knn"):
        idx = (
            (xyz[:, None] - centers[:, :, None]).square().sum(-1).argsort(-1)[:, :, :4]
        )
        return check(m.knn(4, mps(xyz), mps(centers)), idx.int().transpose(1, 2))
    if suffix.endswith("group_points"):
        idx = ids.reshape(2, 3, 3)
        return check(
            m.grouping_operation(mps(feat), mps(idx)),
            torch.stack([x[:, i.long()] for x, i in zip(feat, idx)]),
        )
    if suffix.endswith("ingroup_inds_op"):
        groups = torch.randint(6, (n,))
        out = m.ingroup_inds(mps(groups))
        assert out.is_mps
        return max(
            check(
                out[mps(groups == k)].sort().values,
                torch.arange(int((groups == k).sum())),
            )
            for k in groups.unique()
        )
    if suffix.endswith("pointnet2_utils"):
        best = torch.full((2, n), 1e10)
        idx = torch.zeros(2, 7, dtype=torch.int32)
        for j in range(1, 7):
            best = torch.minimum(
                best,
                (xyz - xyz[torch.arange(2), idx[:, j - 1].long()][:, None])
                .square()
                .sum(-1),
            )
            idx[:, j] = best.argmax(-1)
        return check(m.furthest_point_sample(mps(xyz), 7), idx)
    if suffix.endswith("roipoint_pool3d_cuda"):
        boxes = torch.tensor(
            [
                [
                    [0.0, 0.0, 0.0, 4.0, 4.0, 4.0, 0.0],
                    [4.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0, 4.0, 4.0, 0.0],
                ]
            ]
        ).repeat(2, 1, 1)
        xyz[:, 0, 0] = 0.25
        xyz[:, 1:, 0] = 1.0
        features = feat.transpose(1, 2).contiguous()
        out = mps(torch.zeros(2, 3, 7, 10))
        empty = mps(torch.zeros(2, 3, dtype=torch.int32))
        assert m.forward(mps(xyz), mps(boxes), mps(features), out, empty) == 1
        joined = torch.cat([xyz, features], dim=-1)
        expected = torch.zeros_like(out, device="cpu")
        expected[:, 0] = joined[:, :7]
        expected[:, 2] = joined[:, :1]
        check(empty, torch.tensor([[0, 1, 0]] * 2, dtype=torch.int32))
        return check(out, expected)
    if suffix.endswith("plugin.ops"):
        loc = torch.rand(2, n, 3, 2, 2)
        weights = torch.randn(2, n, 3, 2, 2, 2)
        levels = [torch.randn(2, 2, 8, h, w) for h, w in ((4, 7), (2, 3))]
        result = torch.zeros(2, n, 8)
        for cam in range(2):
            for scale, f in enumerate(levels):
                y = torch.nn.functional.grid_sample(
                    f[:, cam], 2 * loc[:, :, :, cam] - 1, align_corners=False
                )
                result += (
                    y.permute(0, 2, 3, 1)
                    * weights[:, :, :, cam, scale].repeat_interleave(4, dim=-1)
                ).sum(2)
        args = m.feature_maps_format([mps(f) for f in levels])
        return check(
            m.deformable_aggregation_function(*args, mps(loc), mps(weights)), result
        )
    raise ValueError(suffix)


cases = {
    "BEVDet": "mmdet3d.ops.bev_pool_v2.bev_pool",
    "bevfusion": "mmdet3d.ops.bev_pool mmdet3d.ops.gather_points mmdet3d.ops.ball_query mmdet3d.ops.knn mmdet3d.ops.group_points",
    "mmdetection3d": "projects.BEVFusion.bevfusion.ops.bev_pool projects.DSVT.dsvt.ops.ingroup_inds.ingroup_inds_op",
    "OpenPCDet": "pcdet.ops.roipoint_pool3d.roipoint_pool3d_cuda pcdet.ops.pointnet2.pointnet2_batch.pointnet2_utils",
    "Sparse4D": "projects.mmdet3d_plugin.ops",
}


def run(mode):
    results = {}
    for repo, names in cases.items():
        root = ROOT / repo
        sys.path.insert(0, str(root))
        with (
            use_compiler(),
            metalport.enable("mps", root=root, placement=mode) as state,
            torch.inference_mode(),
        ):
            for name in names.split():
                try:
                    mod = importlib.import_module(name)
                    initial = state.counts["compiler/llvm_metal"]
                    errors = [evaluate(mod, name, n) for n in (17, 67, 259)]
                    launches = state.counts["compiler/llvm_metal"] - initial
                    assert launches >= 3
                    results[name] = dict(launches=launches, max_error=max(errors))
                except Exception as exc:
                    traceback.print_exc(limit=6)
                    results[name] = dict(error=repr(exc)[:300])
                print(name, results[name], flush=True)
        sys.path.pop(0)
    return results


if __name__ == "__main__":
    rows = run(sys.argv[2])
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=2) + "\n")
    if any("error" in r for r in rows.values()):
        sys.exit(1)
