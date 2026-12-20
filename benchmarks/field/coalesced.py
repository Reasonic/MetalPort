"""Packed inference collectives and cross-rank disagreement checks."""

import torch
import torch.distributed as dist

from metalport.runtime import Unsupported


def exercise(rank, world, device, count, seed):
    rng = torch.Generator().manual_seed(seed)
    group = dist.group.WORLD
    for i in range(count):
        dtype = (
            torch.float32,
            torch.float16,
            torch.bfloat16,
            torch.int32,
            torch.int64,
        )[i % 5]
        width = 1 + i % 37
        bucket = torch.randint(-2, 3, (width * 3 + 1,), generator=rng)
        expected = [(bucket + j % 2).to(dtype) for j in range(world)]
        flat = expected[rank].to(device, copy=True)

        def split(x):
            return [
                x[:1].reshape(()),
                x[1 : 1 + width],
                x[1 + width :].reshape(2, width),
            ]

        inputs = split(flat)
        outputs = [torch.full_like(flat, -10) for _ in range(world)]
        dist.all_gather_coalesced([split(t) for t in outputs], inputs, group=group)
        assert all(
            torch.equal(a.cpu(), b) for a, b in zip(outputs, expected, strict=True)
        )
        assert torch.equal(flat.cpu(), expected[rank])
        op = dist.ReduceOp
        mode = (
            [op.SUM, op.PRODUCT, op.AVG, op.MIN, op.MAX]
            if dtype.is_floating_point
            else [op.SUM, op.PRODUCT, op.BAND, op.BOR, op.BXOR]
        )[(i // 5) % 5]
        if mode == op.AVG:
            gold = torch.stack(expected).float().mean(0).to(dtype)
        else:
            gold = expected[0].clone()
            fn = {
                op.SUM: torch.add,
                op.PRODUCT: torch.mul,
                op.MIN: torch.minimum,
                op.MAX: torch.maximum,
                op.BAND: torch.bitwise_and,
                op.BOR: torch.bitwise_or,
                op.BXOR: torch.bitwise_xor,
            }[mode]
            for x in expected[1:]:
                gold = fn(gold, x)
        dist.all_reduce_coalesced(inputs, op=mode, group=group)
        assert torch.equal(flat.cpu(), gold)
        whole = expected[rank].to(device, copy=True)
        dist.all_reduce(whole, op=mode, group=group)
        assert torch.equal(whole.cpu(), gold)
        root = i % world
        raw = expected[rank].to(device, copy=True)
        dist.reduce(raw, op=mode, group=group, group_dst=root)
        assert torch.equal(raw.cpu(), gold if rank == root else expected[rank])
        dist.broadcast(raw, group=group, group_src=root)
        assert torch.equal(raw.cpu(), gold)
        packet = expected[rank].to(device, copy=True)
        dist.gather(
            packet, outputs if rank == root else None, group=group, group_dst=root
        )
        dist.scatter(
            packet, outputs[::-1] if rank == root else None, group=group, group_src=root
        )
        assert torch.equal(packet.cpu(), expected[world - 1 - rank])
        stack = expected[rank].to(device, copy=True).repeat(world, 1)
        dist.reduce_scatter_tensor(flat, stack, op=mode, group=group)
        assert torch.equal(flat.cpu(), gold)
        dist.reduce_scatter(flat, list(stack.unbind()), op=mode, group=group)
        assert torch.equal(flat.cpu(), gold)
    return 9 * count


def reject(rank, world, device):
    x = torch.full((12,), rank + 1, device=device, dtype=torch.int32)
    a, b = x[:6], x[6:]
    group = dist.group.WORLD
    rows = [[torch.full_like(a, -5), torch.full_like(b, -5)] for _ in range(world)]
    bad = (
        lambda: dist.all_reduce_coalesced([a, b] if rank else [a, x[5:11]]),
        lambda: dist.all_reduce_coalesced([a, b] if rank else [a.view(2, 3), b]),
        lambda: dist.all_reduce_coalesced([a, b] if rank else [x[:5], x[5:]]),
        lambda: dist.all_reduce_coalesced([a, b] if rank else [a, b.float()]),
        lambda: dist.all_reduce_coalesced([a, b], op=dist.ReduceOp.AVG),
        lambda: dist.all_reduce_coalesced([a, b], async_op=rank == 0),
        lambda: dist.all_reduce_coalesced([a, b]) if rank else dist.all_reduce(x),
        lambda: dist.all_gather_coalesced(rows if rank else rows[:-1], [a, b]),
        lambda: dist.all_gather_coalesced(rows if rank else [rows[0]] * world, [a, b]),
        lambda: dist.all_gather_coalesced(
            rows if rank else [[a, b], *rows[1:]], [a, b]
        ),
        lambda: dist.all_gather_coalesced(rows, [a, b])
        if rank
        else dist.all_reduce_coalesced([a, b]),
        lambda: dist.reduce(a, dst=0 if rank == 0 else None, group=group, group_dst=0),
        lambda: dist.broadcast(a, group_src=0, group=group if rank else None),
        lambda: dist.all_reduce(x, group=object() if rank else group),
    )
    for fn in bad:
        try:
            fn()
        except Unsupported:
            pass
        else:
            raise AssertionError("Invalid collective accepted")
        assert torch.all(x == rank + 1) and all(
            torch.all(t == -5) for row in rows for t in row
        )
        probe = x.clone()
        dist.all_reduce_coalesced([probe[:6], probe[6:]], group=group)
        assert torch.all(probe == world * (world + 1) // 2)
    return len(bad)
