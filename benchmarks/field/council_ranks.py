"""Two local Gloo ranks, one CPU and one MPS, with bitmask agreement checks."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist
from torch.multiprocessing import spawn

from metalport.benchmark import runtime_info
from metalport.collectives import staged_gloo
from metalport.runtime import Unsupported

OPS = {"band": torch.bitwise_and, "bor": torch.bitwise_or, "bxor": torch.bitwise_xor}


def test(rank, kind):
    device = "mps" if rank else "cpu"
    for i, dtype in enumerate((torch.int32, torch.int64)):
        x = torch.arange(34, dtype=dtype).reshape(2, 17) - 12
        y = x.flip(1) ^ (1 << (30 + 32 * i))
        tensor = (x, y)[rank].to(device, copy=True)
        if kind in OPS:
            dist.all_reduce(tensor, op=getattr(dist.ReduceOp, kind.upper()))
            expected = OPS[kind](x, y)
        else:
            buf = torch.zeros_like(tensor[0])
            if kind == "scatter_list":
                dist.reduce_scatter(buf, list(tensor.unbind()), op=dist.ReduceOp.BOR)
                expected = (x | y)[rank]
            else:
                dist.reduce_scatter_tensor(buf, tensor, op=dist.ReduceOp.BXOR)
                expected = (x ^ y)[rank]
            assert torch.equal(tensor.cpu(), (x, y)[rank])
            tensor = buf
        assert torch.equal(tensor.cpu(), expected)


def worker(rank, folder):
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=(folder / "group").as_uri(),
        timeout=timedelta(seconds=40),
    )
    rows = []
    try:
        with torch.inference_mode(), staged_gloo():
            for name in (*OPS, "scatter_list", "scatter_tensor"):
                row = dict(name="U16/" + name)
                try:
                    test(rank, name)
                    row.update(checks=2)
                except Unsupported as exc:
                    row.update(error=type(exc).__name__, detail=str(exc))
                rows.append(row)
            for dtype, op in (
                (torch.float32, dist.ReduceOp.BAND),
                (torch.int64, dist.ReduceOp.BOR if rank else dist.ReduceOp.BXOR),
            ):
                x = torch.full(
                    (17,), rank + 3, dtype=dtype, device="mps" if rank else "cpu"
                )
                before = x.clone()
                try:
                    dist.all_reduce(x, op=op)
                except Unsupported:
                    assert torch.equal(x, before)
                else:
                    raise AssertionError("Invalid bitmask collective accepted")
            dist.all_reduce(x)
            assert x.eq(7).all()
        (folder / f"{rank}.json").write_text(json.dumps(rows))
    finally:
        dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if (
        not __debug__
        or not torch.backends.mps.is_available()
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
    ):
        p.error("Requires MPS, disabled fallback and assertions")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp).resolve()
        spawn(worker, args=(folder,), nprocs=2)
        a, b = [json.loads((folder / f"{i}.json").read_text()) for i in range(2)]
    assert a == b
    args.output.write_text(
        json.dumps(
            dict(software=runtime_info(torch), implicit_fallback=False, rows=a),
            indent=2,
        )
        + "\n"
    )
    print(a)
    if any("error" in row for row in a):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
