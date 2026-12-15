"""FCGF ResUNetBN2C inference. Architecture by Choy et al., see FCGF-LICENSE."""
import argparse
import hashlib
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

import numpy as np
import torch
from torch.nn.functional import normalize
from metalport.runtime import session
from metalport.sparse import (downsample, fold_batch_norm, neighborhood,
                              sparse_conv3d, unique_rows)

DATA = Path(__file__).resolve().parent / ".cache/fcgf"
VOXEL = 0.025


class _Config(dict):
    """Only store the old EasyDict checkpoint's fields."""


def load_weights():
    with (DATA / "weights.pth").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != "a23cfd3d33b5aef2bd2518a51d16acb5a78e554ea89c0d32f052f99b86178e32":
            raise ValueError("Unexpected checkpoint. Run sh fetch_fcgf.sh")
        f.seek(0)
        with torch.serialization.safe_globals([(_Config, "easydict.EasyDict")]):
            return torch.load(f, map_location="cpu", weights_only=True)["state_dict"]


def read_cloud(path):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    if path.suffix.lower() == ".ply":
        import trimesh
        return np.asarray(trimesh.load(path, process=False).vertices)
    raise ValueError("Supply an XYZ .npy or a .ply file")


def voxelize(points):
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or points.dtype.kind not in "fiu" or not np.isfinite(points).all()):
        raise ValueError("Expected finite, nonempty N x 3 points in meters")
    grid = np.floor(points.astype(np.float64, copy=False) / VOXEL)
    if np.abs(grid).max() >= 2**31:
        raise ValueError("Coordinates exceed the supported voxel range")
    return unique_rows(grid.astype(np.int64))


def prepare(grid, device, *, host_maps=False):
    builder = "cpu" if host_maps else device
    maps = {"1": neighborhood(grid, 7, device=builder).to(device)}
    for i in range(1, 5):
        maps[f"block{i}"] = neighborhood(grid, device=builder).to(device)
        if i < 4:
            coarse = downsample(grid)
            edge = neighborhood(grid, stride=2, targets=coarse, device=builder)
            maps[str(i+1)] = edge.to(device)
            maps[f"{i+1}_tr"] = edge.reverse().to(device)
            grid = coarse
    return maps


class FCGF:
    def __init__(self, state, device, dtype=torch.float32):
        self.device, self.dtype = device, dtype
        self.params = {}
        for key, weight in state.items():
            if not key.endswith(".kernel"):
                continue
            name = key.removesuffix(".kernel")
            norm = name.replace("conv", "norm") + ".bn."
            bias = state.get(name + ".bias")
            if norm + "weight" in state:
                weight, bias = fold_batch_norm(weight, *(state[norm + k] for k in
                    ("weight", "bias", "running_mean", "running_var")), bias=bias)
            self.params[name] = (weight.to(device, dtype),
                                 None if bias is None else bias.flatten().to(device, dtype))

    def __call__(self, maps):
        def stage(x, name, level):
            y = sparse_conv3d(x, maps[name], *self.params["conv" + name])
            plan = maps["block" + str(level)]
            block = f"block{name}.conv"
            z = sparse_conv3d(y, plan, *self.params[block+"1"]).relu_()
            return sparse_conv3d(z, plan, *self.params[block+"2"]).add_(y).relu_()

        x = torch.ones((maps["1"].n_in, 1), dtype=self.dtype, device=self.device)
        skips = []
        for i in range(1, 5):
            x = stage(x, str(i), i)
            skips.append(x)
        for i in (4, 3, 2):
            x = torch.cat((stage(x, f"{i}_tr", i-1), skips[i-2]), dim=1)
        x = (x @ self.params["conv1_tr"][0]).relu_()
        w, b = self.params["final"]
        return normalize(torch.addmm(b, x, w).float(), dim=1)

    def extract(self, points):
        grid, keep = voxelize(points)
        features = self(prepare(grid, self.device))
        return dict(points=points[keep], indices=keep, voxels=grid, descriptors=features.cpu().numpy())


def main():
    parser = argparse.ArgumentParser(description="Extract 32D descriptors for an indoor scan in meters")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--half", action="store_true")
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("Output must end in .npz")
    with session(args.device):
        model = FCGF(load_weights(), args.device, torch.float16 if args.half else torch.float32)
        result = model.extract(read_cloud(args.input))
        if not np.isfinite(result["descriptors"]).all():
            raise ValueError("Nonfinite descriptors")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.output, **result)
        print(f"Saved {len(result['points'])} descriptors to {args.output}")


if __name__ == "__main__":
    main()
