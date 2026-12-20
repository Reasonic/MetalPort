"""Rooted collectives with independent expected values and rank disagreement tests."""

import argparse
from contextlib import nullcontext
from datetime import timedelta
import json
import os
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from metalport.benchmark import runtime_info
from metalport.collectives import staged_gloo
from metalport.runtime import Unsupported


def exercise(rank, world, device, count, seed):
    rng = torch.Generator().manual_seed(seed)
    calls = 0
    for i in range(count):
        root = (i // 5) % world
        dtype = (
            torch.float32,
            torch.bfloat16,
            torch.float16,
            torch.int32,
            torch.int64,
        )[i % 5]
        # Exact values, including after a four-rank sum in BF16.
        original = torch.randint(
            -20, 20, (1 + i % 7, 1 + (13 * i) % 129), generator=rng
        )
        expected = [(original + j).to(dtype) for j in range(world)]
        local = expected[rank].to(device, copy=True)
        gathered = (
            [torch.empty_like(local) for _ in range(world)] if rank == root else None
        )
        dist.gather(local, gather_list=gathered, dst=root)
        assert torch.equal(local.cpu(), expected[rank])
        if rank == root:
            assert all(
                torch.equal(t.cpu(), ref)
                for t, ref in zip(gathered, expected, strict=True)
            )
        target = torch.full_like(local, 63)
        packets = list(reversed(gathered)) if rank == root else None
        dist.scatter(target, scatter_list=packets, src=root)
        assert torch.equal(target.cpu(), expected[world - 1 - rank])
        if rank == root:
            assert all(
                torch.equal(t.cpu(), ref)
                for t, ref in zip(gathered, expected, strict=True)
            )
        op = (dist.ReduceOp.SUM, dist.ReduceOp.MIN, dist.ReduceOp.MAX)[i % 3]
        dist.reduce(local, dst=root, op=op)
        if rank == root:
            gold = (sum(expected), expected[0], expected[-1])[i % 3]
            assert torch.equal(local.cpu(), gold)
        calls += 3
    return calls


def reject(rank, world, device):
    # These invalid operations must never be issued to the native backend.
    values = torch.full((7,), rank + 1, device=device)
    slots = [torch.full_like(values, -1) for _ in range(world)]
    for invalid in (
        lambda: dist.reduce(values, dst=rank),
        lambda: dist.reduce(values, dst=0, async_op=rank == 1),
        lambda: dist.gather(values, slots if rank == 0 else None, dst=rank),
        lambda: dist.gather(values, [slots[0]] * world if rank == 0 else None, dst=0),
        lambda: dist.scatter(
            values, [values, *slots[1:]] if rank == 0 else None, src=0
        ),
        lambda: dist.scatter(values, slots if rank == 0 else None, src=0)
        if rank
        else dist.gather(values, slots, dst=0),
        lambda: dist.scatter(values, slots[:-1] if rank == 0 else None, src=0),
        lambda: dist.gather(values, slots, dst=0),
    ):
        try:
            invalid()
        except Unsupported:
            pass
        else:
            raise AssertionError("Invalid operation was accepted")
        assert values.eq(rank + 1).all() and all(t.eq(-1).all() for t in slots)
        fresh = values.clone()
        dist.reduce(fresh, dst=world - 1)
        if rank == world - 1:
            assert fresh.eq(world * (world + 1) // 2).all()
    return 8


def worker(rank, a, folder):
    torch.set_num_threads(1)
    native = a.device == "cuda"
    device = a.device
    if native:
        torch.cuda.set_device(rank)
        device = f"cuda:{rank}"
    elif device == "mixed":
        device = "cpu" if rank % 2 == 0 else "mps"
    backend = "nccl" if native else "gloo"
    dist.init_process_group(
        backend,
        init_method=(folder / "store").as_uri(),
        world_size=a.world,
        rank=rank,
        timeout=timedelta(seconds=120),
    )
    try:
        with torch.inference_mode(), nullcontext() if native else staged_gloo():
            if a.coalesced:
                from . import coalesced

                calls = coalesced.exercise(rank, a.world, device, a.count, a.seed)
                failures = coalesced.reject(rank, a.world, device)
            else:
                calls = exercise(rank, a.world, device, a.count, a.seed)
                failures = 0 if native else reject(rank, a.world, device)
            result = dict(
                rank=rank,
                backend=backend,
                device=device,
                calls=calls,
                rejected=failures,
                recovered=failures,
            )
            if native:
                result["gpu"] = torch.cuda.get_device_name(rank)
                result["nccl"] = torch.cuda.nccl.version()
            (folder / f"rank-{rank}.json").write_text(json.dumps(result))
    finally:
        dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--world", type=int, choices=(2, 4), default=2)
    p.add_argument("--device", choices=("cpu", "mixed", "mps", "cuda"), default="mixed")
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--seed", type=int, default=195171)
    p.add_argument("--coalesced", action="store_true")
    a = p.parse_args()
    if a.coalesced and a.device == "cuda":
        p.error("Packed group tests require staged Gloo")
    if not __debug__ or a.count < 1:
        p.error("Enable assertions and specify a positive case count")
    if a.device in ("mps", "mixed"):
        if (
            not torch.backends.mps.is_available()
            or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
        ):
            p.error("Requires MPS with fallback disabled")
    if a.device == "cuda" and (
        torch.cuda.device_count() < a.world or not dist.is_nccl_available()
    ):
        p.error("Requires one CUDA device per rank and the NCCL backend")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp).resolve()
        mp.spawn(worker, args=(a, folder), nprocs=a.world)
        rows = [
            json.loads((folder / f"rank-{r}.json").read_bytes()) for r in range(a.world)
        ]
    data = dict(
        software=runtime_info(torch),
        seed=a.seed,
        coalesced=a.coalesced,
        count=a.count,
        rows=rows,
        physical_gpus=a.world if a.device == "cuda" else int(a.device != "cpu"),
    )
    a.out.write_text(json.dumps(data, indent=2) + "\n")
    print(rows[0], flush=True)


if __name__ == "__main__":
    main()
