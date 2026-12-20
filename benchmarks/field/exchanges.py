"""Uneven row gathers and multi-operation reductions in local Gloo processes."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import tempfile
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from metalport.benchmark import runtime_info
from metalport.collectives import staged_gloo
from metalport.runtime import Unsupported


def exercise(rank, world, count, seed, device):
    rng = torch.Generator().manual_seed(seed)
    dtypes = [torch.float32, torch.int32, torch.float16, torch.int64, torch.bfloat16]
    modes = [dist.ReduceOp.SUM, dist.ReduceOp.MIN, dist.ReduceOp.MAX]
    for i in range(count):
        dtype = dtypes[i % len(dtypes)]
        mode = modes[i % len(modes)]
        width = (1, 5, 17, 31, 128)[(i // 5) % 5]
        size = (i % 23) + 1
        base = torch.randint(-12, 13, (world, world, size, width), generator=rng).to(dtype)
        expected = (base.sum(0) if mode == modes[0] else base.amin(0)
                    if mode == modes[1] else base.amax(0)).to(dtype)
        parts = base[rank].to(device, copy=True)
        local = parts.clone()
        dist.all_reduce(local, op=mode)
        assert torch.equal(local.cpu(), expected)
        for listed in (True, False):
            dest = torch.full_like(parts[0], 55)
            if listed:
                dist.reduce_scatter(dest, list(parts.unbind()), op=mode)
            else:
                dist.reduce_scatter_tensor(dest, parts, op=mode)
            assert torch.equal(dest.cpu(), expected[rank])
            assert torch.equal(parts.cpu(), base[rank])
        lens = [0] * world if i % 31 == 0 else torch.randint(0, size+1, (world,), generator=rng).tolist()
        targets = [torch.full((n, width), 55, dtype=dtype, device=device) for n in lens]
        dist.all_gather(targets, parts[0, :lens[rank]])
        for j, target in enumerate(targets):
            assert torch.equal(target.cpu(), base[j, 0, :lens[j]])
    x = torch.full((3, 5), rank, dtype=torch.float32, device=device)
    outputs = [torch.full_like(x, 55) for _ in range(world)]
    parts = [x] * world
    for invalid in (
        lambda: dist.all_gather(outputs if rank else [x, *outputs[1:]], x),
        lambda: dist.all_gather(outputs if rank else [*outputs[:-1], outputs[-1][:2]], x),
        lambda: dist.reduce_scatter(outputs[0], parts if rank else parts[:-1]),
        lambda: dist.reduce_scatter(outputs[0] if rank else x, parts),
        lambda: dist.reduce_scatter(outputs[0], parts) if rank else
                dist.reduce_scatter_tensor(outputs[0], torch.stack(parts)),
        lambda: dist.all_reduce(x, op=dist.ReduceOp.MAX if rank else dist.ReduceOp.MIN),
        lambda: dist.all_reduce(x, op=dist.ReduceOp.PRODUCT if rank else dist.ReduceOp.SUM),
    ):
        try:
            invalid()
        except Unsupported:
            assert (x == rank).all() and all((t == 55).all() for t in outputs)
        else:
            raise AssertionError("Peer mismatch accepted")
    dist.all_reduce(x, op=dist.ReduceOp.MAX)
    assert (x == world - 1).all()
    return dict(valid=4*count + 1, rejected=7)


def worker(rank, path, args):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=args.world, init_method="file://" + path,
                            timeout=timedelta(seconds=90))
    try:
        with torch.inference_mode(), staged_gloo():
            result = exercise(rank, args.world, args.count, args.seed, "mps")
        if rank == 0:
            print(result, flush=True)
    finally:
        dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--world", type=int, default=2, choices=(2, 4))
    p.add_argument("--count", type=int, default=150)
    p.add_argument("--seed", type=int, default=201200)
    args = p.parse_args()
    assert __debug__ and args.count > 0 and not args.dest.exists()
    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0" and os.environ.get("GLOO_SOCKET_IFNAME") == "lo0"
    info = runtime_info(torch)
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        mp.spawn(worker, args=(str(Path(folder) / "store"), args), nprocs=args.world)
    assert info == runtime_info(torch)
    report = dict(software=info, seconds=time.monotonic()-start, world=args.world, count=args.count,
                  seed=args.seed, valid=4*args.count+1, rejected=7)
    args.dest.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
