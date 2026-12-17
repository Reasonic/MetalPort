"""Execute additional previously rejected RawKernel paths against CPU controls."""

import argparse
import json
import os
from pathlib import Path

import torch

import metalport
from benchmarks.cupy.numerical import replay
from benchmarks.cupy.run import LOCK
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler


def recipes(n):
    for flag, dtype in enumerate((torch.float32, torch.float16)):
        x = torch.randn(n).to(dtype)
        x[::7] = 0
        dy = torch.randn_like(x)
        for i in (27, 164):
            derivative = 0.25 if i == 27 else x.float() + 0.25
            expected = torch.where(x >= 0, dy.float(), dy.float() * derivative).to(
                dtype
            )
            yield (
                i,
                str(dtype),
                [x, dy, torch.zeros_like(x), 0.25, n, flag],
                2,
                expected,
            )

    indices = torch.arange(n) % 5
    normals = torch.randn(4, 3)
    colors = torch.rand(4, 3)
    key = (normals @ torch.tensor([0.4, -0.55, 0.73])).relu()
    fill = (normals @ torch.tensor([-0.6, 0.2, 0.3])).relu()
    shade = 0.22 + 0.78 * key + 0.35 * fill
    rgba = torch.full((n, 4), 255, dtype=torch.uint8)
    rgba[:, :3] = ((colors * shade[:, None]).clamp(max=1) * 255).byte()[indices - 1]
    rgba[indices == 0] = 0
    yield (
        114,
        "rgba",
        [indices, normals, colors, torch.full_like(rgba, 173), n, 1],
        3,
        rgba,
    )

    points = torch.randn(n, 2, 3)
    points[0, 0] = points[0, 1] + torch.tensor([1.0, 0.0, 0.0])
    angle = torch.linspace(-0.8, 0.8, n)
    angle[n // 2] = 0
    tangent = angle.tan()[:, None, None]

    def normalize(x):
        return x / (x.norm(dim=-1, keepdim=True) + 1.0e-7)

    ab = normalize(points[:, 0] - points[:, 1])
    axis = torch.zeros_like(ab)
    axis[:, 0] = 1
    axis[0] = torch.tensor([0.0, 0.0, 1.0])
    x = normalize(torch.linalg.cross(axis, ab))
    y = torch.linalg.cross(x, ab)
    steps = 5
    rot = torch.arange(steps)[:, None] * (2 * torch.pi / steps)
    offset = rot.cos() * x[:, None, :] + rot.sin() * y[:, None, :]
    up = normalize(
        tangent * offset + torch.where(tangent > 0, ab[:, None, :], -ab[:, None, :])
    )
    yield (
        178,
        "rotation",
        [
            points,
            torch.zeros(1),
            angle,
            torch.zeros_like(up),
            torch.arange(n * 2, dtype=torch.int32),
            torch.zeros(3),
            1.0,
            n,
            steps,
            1,
            1,
            1,
        ],
        3,
        up,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    if (
        not __debug__
        or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
        or not torch.backends.mps.is_available()
    ):
        parser.error("Requires MPS, assertions and fallback disabled")
    data = dict(
        software=runtime_info(torch), manifest=LOCK, implicit_fallback=False, rows=[]
    )
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for n in (17, 131):
            torch.manual_seed(235000 + n)
            for i, variant, inputs, out, ref in recipes(n):
                err = replay(i, inputs, out, ref, n, state)
                data["rows"].append(
                    dict(id=i, n=n, variant=variant, error=err, passed=True)
                )
    args.dest.parent.mkdir(parents=True, exist_ok=True)
    args.dest.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(len(data["rows"]), "checks passed")
