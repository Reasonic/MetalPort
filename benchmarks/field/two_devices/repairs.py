"""Run only the two explicitly edited CuPy kernels against independent controls."""

import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch

from benchmarks.cupy.recovery import snapshot_solver, repair_sort
from benchmarks.cupy.block_checks import blocks
from benchmarks.cupy.extended_checks import wide_launches

LOCK = {
    5: "476f424d4f0ab01e8c88289d14c2d0b2505979300f916768a579c351c9e4df8c",
    104: "5a80ead0a4e89284f0bef520a154cc8ac1948c413029714aa3bdd79a9f3f8555",
}
ROOT = Path(".cache/rtx/follow")


def trials():
    for j in range(8):
        # Integer draws and exact power-of-two scaling avoid differences in
        # vectorized normal sampling between x86 and Apple Silicon.
        rng = np.random.default_rng(14071 + j)
        n = 6 if j % 2 else 4
        shape = (n, n, n)
        rho = (
            torch.from_numpy(rng.integers(256, 512, shape, dtype=np.int32)).float()
            / 256
        )
        q = (
            torch.from_numpy(
                rng.integers(-512, 513, (*shape, 4), dtype=np.int32)
            ).float()
            / 256
        )
        i, _, args, slots, ref, grid, block = next(
            row
            for row in wide_launches(bool(j % 2), solver_vectors=(rho, q))
            if row[0] == 5
        )
        # Supply independent, valid allocations even for the dead momentum read.
        for k, t in enumerate(args):
            if t is None:
                args[k] = torch.zeros_like(args[4])
        yield i, args, slots, ref, grid, block
    for large in (False, True):
        i, _, args, slot, ref, grid, block = next(
            row for row in blocks(large) if row[0] == 104 and row[1]
        )
        yield i, args, (slot,), (ref,), grid, block
    for count in [1, 7, 64, 65]:
        q = (
            torch.tensor([[0.0, 0.0, 2.0, 2.0, math.pi / 4], [9.0, 0.0, 2.0, 2.0, 0.0]])
            .repeat((count + 1) // 2, 1)[:count]
            .clone()
        )
        b = torch.tensor([[0.0, 0.0, 2.0, 2.0, 0.0]])
        # Two concentric squares at 45 degrees intersect in a regular octagon.
        inter = 4 - 2 * (2 - math.sqrt(2)) ** 2
        for criterion, value in [
            (-1, inter / (8 - inter)),
            (0, inter / 4),
            (1, inter / 4),
            (2, inter),
        ]:
            ref = torch.zeros(1, count)
            ref[:, ::2] = value
            yield (
                104,
                [q, b, count, 1, torch.full_like(ref, -91), criterion],
                (4,),
                (ref,),
                (1, (count + 63) // 64),
                (64,),
            )


def compare(cp, device):
    kernels = {}
    for i, name, edited, src in json.loads(Path(".cache/rtx/cases.json").read_bytes()):
        assert edited is False and i not in kernels
        code = {5: snapshot_solver, 104: repair_sort}[i](src)
        assert hashlib.sha256(code.encode()).hexdigest() == LOCK[i]
        kernels[i] = cp.RawKernel(code, name)
        kernels[i].compile()
    controls = (
        {} if device == "cuda" else np.load(ROOT / "repairs.npz", allow_pickle=False)
    )
    rows = []
    for j, (idx, args, slots, ref, grid, block) in enumerate(trials()):
        values = []
        digest = hashlib.sha256()
        for x in args:
            if torch.is_tensor(x):
                digest.update(x.numpy().tobytes())
                values.append(
                    cp.asarray(x.numpy())
                    if device == "cuda"
                    else cp.asarray(x.to(device))
                )
            else:
                digest.update(str(x).encode())
                values.append(
                    (np.int32(x) if type(x) is int else np.float32(x))
                    if device == "cuda"
                    else x
                )
        if device == "cuda":
            controls[f"input_{j}"] = np.frombuffer(digest.digest(), dtype=np.uint8)
        else:
            assert digest.digest() == controls[f"input_{j}"].tobytes()
        kernels[idx](grid, block, tuple(values))
        errs = [0.0, 0.0]
        for k, t in enumerate(args):
            if not torch.is_tensor(t):
                continue
            y = cp.asnumpy(values[k])
            if k not in slots:
                np.testing.assert_array_equal(y, t.numpy())
                continue
            key = f"{j}_{k}"
            if device == "cuda":
                controls[key] = y
            for p, v in enumerate([ref[slots.index(k)].numpy(), controls[key]]):
                assert np.isfinite(y).all()
                np.testing.assert_allclose(y, v, rtol=3e-5, atol=3e-5)
                errs[p] = max(errs[p], float(np.max(abs(y - v))))
        rows.append(
            dict(case=idx, inputs=digest.hexdigest(), cpu=errs[0], cuda=errs[1])
        )
    if device == "cuda":
        np.savez_compressed(ROOT / "repairs.npz", **controls)
    return rows


@torch.inference_mode()
def main(device, out):
    ROOT.mkdir(exist_ok=True, parents=True)
    if device == "cuda":
        import cupy as cp

        rows = compare(cp, device)
    else:
        import metalport
        from metalport import cupy_ops as cp
        from metalport.compiler import use_compiler

        assert device == "mps" and os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
        with use_compiler(), metalport.enable("mps") as state:
            rows = compare(cp, device)
            assert state.counts["compiler/llvm_metal"] == len(rows)
    Path(out).write_text(
        json.dumps(
            dict(torch=torch.__version__, device=device, edited=LOCK, rows=rows),
            indent=1,
        )
        + "\n"
    )
    print(device, len(rows), max(r["cpu"] for r in rows), max(r["cuda"] for r in rows))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks required")
    main(*sys.argv[1:])
