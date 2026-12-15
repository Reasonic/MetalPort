"""Estimate a rigid source-to-reference transform from two indoor scans."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

import numpy as np
import torch

from fcgf import FCGF, load_weights, read_cloud, VOXEL
from metalport.runtime import session
from metalport.matching import nearest


def mutual(a, b, device):
    """Exact mutual nearest neighbors of unit descriptors by blocked dot product."""
    a, b = (torch.as_tensor(f, device=device) for f in (a, b))
    forward, reverse = nearest(a, b)
    f = forward.cpu().numpy()
    ids = np.flatnonzero(reverse.cpu().numpy()[f] == np.arange(len(f)))
    return ids, f[ids]


def fit(src, dst):
    # Batched Kabsch with explicit rejection of reflections.
    x, y = src.mean(-2, keepdims=True), dst.mean(-2, keepdims=True)
    u, s, vh = np.linalg.svd((src-x).swapaxes(-2, -1) @ (dst-y))
    u[..., :, -1] *= np.sign(np.linalg.det(u @ vh))[..., None]
    r = u @ vh
    return r, y-x@r, s[..., 1]


def estimate(src, dst, radius=2*VOXEL):
    src, dst = np.asarray(src, dtype=np.float64), np.asarray(dst, dtype=np.float64)
    if len(src) < 6:
        raise ValueError("Too few mutual matches")
    rng = np.random.default_rng(42)
    ids = rng.integers(0, len(src), (4096, 3))
    # A rigid pose cannot move either endpoint by < radius if the edge
    # lengths differ by > 2*radius. Reject these triples before the SVD.
    def edges(triangles):
        return np.linalg.norm(triangles - triangles[:, [1, 2, 0]], axis=2)
    a, b = src[ids], dst[ids]
    valid = (abs(edges(a) - edges(b)) <= 2*radius).all(1)
    if not valid.any():
        raise ValueError("No geometrically consistent matches")
    r, t, spread = fit(a[valid], b[valid])
    # Score hypotheses on a bounded subset, then refit using all inliers.
    best = 0
    sample = rng.choice(len(src), min(1024, len(src)), replace=False)
    pose = None
    for i in range(0, len(r), 128):
        rot, trans = r[i:i+128], t[i:i+128]
        moved = torch.from_numpy(src[sample]) @ torch.from_numpy(rot)
        diff = moved.numpy() + trans - dst[sample]
        hits = (np.einsum("ijk,ijk->ij", diff, diff) < radius**2).sum(1)
        hits[spread[i:i+128] < 1e-6] = 0
        j = hits.argmax()
        if hits[j] > best:
            best, pose = hits[j], (r[i+j], t[i+j])
    if pose is None:
        raise ValueError("Degenerate correspondences")
    rot, trans = pose
    for _ in range(5):
        mask = np.linalg.norm(np.einsum("ij,jk->ik", src, rot) + trans - dst, axis=1) < radius
        if mask.sum() < 6:
            raise ValueError("Insufficient alignment consensus")
        rot, trans, spread = fit(src[mask], dst[mask])
        if spread < 1e-6:
            raise ValueError("Degenerate alignment")
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rot.T, trans[0]
    inliers = np.linalg.norm(np.einsum("ij,jk->ik", src, rot) + trans - dst, axis=1) < radius
    return dict(transform=transform.tolist(), matches=len(src), inliers=int(inliers.sum()),
                inlier_radius_m=radius)


def align(source, target, device):
    i, j = mutual(source["descriptors"], target["descriptors"], device)
    src, dst = source["points"], target["points"]
    return estimate(src[i], dst[j])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="mps", choices=["cpu", "mps"])
    p.add_argument("--half", action="store_true")
    args = p.parse_args()
    if args.output.suffix != ".json":
        p.error("Expected a .json output")
    with session(args.device):
        net = FCGF(load_weights(), args.device, torch.float16 if args.half else torch.float32)
        report = align(net.extract(read_cloud(args.source)), net.extract(read_cloud(args.reference)), args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
