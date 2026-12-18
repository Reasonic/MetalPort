"""Stress cached attention across variable batches and overlapping indexed writes."""

import argparse
import json
import os
from pathlib import Path
import random

import torch
from torch.export import Dim

from metalport.benchmark import runtime_info
from metalport.graph import capture_dynamic
from metalport.runtime import Unsupported, session


class Patches(torch.nn.Module):
    def __init__(self, views):
        super().__init__()
        self.views = views

    def forward(self, state, q, patch, slots, ragged, tail, mask, read):
        # Update K and V through the same selectors. Only the second write
        # differs by batch. Each individual operation has unique indices.
        for i in range(2):
            bank = state[i]
            if self.views:
                bank.transpose(2, 3).index_copy_(-1, slots, patch[i].transpose(2, 3))
            else:
                bank.index_copy_(2, slots, patch[i])
            bank.scatter_(2, ragged, patch[i] + 1)
            if self.views:
                bank.permute(2, 0, 1, 3)[tail] = (patch[i] - 1).permute(2, 0, 1, 3)
            else:
                bank.index_copy_(2, tail, patch[i] - 1)
        scores = (q @ state[0].transpose(-1, -2)) * 0.125
        p = (scores + mask).softmax(-1)
        return p @ state[1], p, state.index_select(3, read), state[0, :, :, 0]


@torch.inference_mode()
def stress(n, dtype, seed, views):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    heads, cap, width = 2, 131, 64

    def rand(*shape):
        return torch.randn(*shape, dtype=dtype, device="mps")

    def state(b):
        return rand(2, b, heads, cap, width)

    def sample(b, size, kind):
        def rows():
            # Vary snapshot fragmentation without scatter races.
            start = rng.randrange(cap - size + 1)
            items = list(range(start, start + size))
            if kind == 1:
                items.reverse()
            elif kind == 2:
                items = rng.sample(range(cap), size)
            elif kind == 3:
                rng.shuffle(items)
            return items

        shape = (b, heads, size, width)
        first = rows()
        last = first[::-1] if kind == 3 else rows()
        if views:
            last = [x - cap if i % 2 == 0 else x for i, x in enumerate(last)]
        ragged = torch.tensor([rows() for _ in range(b)], device="mps")
        mask = rand(b, 1, size, cap)
        mask[:, :, :, -3:] = -torch.inf
        return [
            rand(*shape),
            rand(2, *shape),
            torch.tensor(first, device="mps"),
            ragged[:, None, :, None].expand(shape).contiguous(),
            torch.tensor(last, device="mps"),
            mask,
            torch.tensor([0, cap - 1], device="mps"),
        ]

    b = Dim("batch", min=1, max=4)
    t = Dim("chunk", min=1, max=90)
    axes = (
        {1: b},
        {0: b, 2: t},
        {1: b, 3: t},
        {0: t},
        {0: b, 2: t},
        {0: t},
        {0: b, 2: t},
        {},
    )
    net = Patches(views).eval()
    graphs = {}
    for mode in ("staged", "journal"):
        graphs[mode] = capture_dynamic(
            net,
            (state(2), *sample(2, 5, 0)),
            axes,
            mutable_inputs=(0,),
            state_mode=mode,
            fuse_attention="scores",
        )
        assert graphs[mode].fusions == 1

    lengths = [1, 2, 3, 7, 16, 31, 63, 64, 65, 90]
    counts = {}
    for i in range(n):
        size = lengths[i % len(lengths)]
        batch = 1 + rng.randrange(4)
        args = sample(batch, size, i // len(lengths) % 4)
        ref = state(batch)
        before = ref.clone()
        expected = net(ref, *args)
        invalid = list(args)
        # Reject an invalid first, second, third update or a final read.
        field = (2, 3, 4, 6)[i % 4]
        bad = invalid[field] = args[field].clone()
        bad.flatten()[rng.randrange(bad.numel())] = (
            -cap - 1 if views and field == 4 else -1,
            cap,
            2**32 + 1,
            -(2**40),
        )[i // 4 % 4]
        for mode, graph in graphs.items():
            with session("mps") as stats:
                actual = before.clone()
                try:
                    graph.replay(actual, *invalid)
                except Unsupported as exc:
                    assert "index" in str(exc).lower()
                else:
                    raise AssertionError("Accepted bad offset")
                assert torch.equal(actual, before)
                result = graph.replay(actual, *args)
                assert torch.equal(actual, ref)
                for x, y in zip(expected, result, strict=True):
                    assert torch.equal(x, y)
                    assert (
                        y.untyped_storage().data_ptr()
                        != actual.untyped_storage().data_ptr()
                    )
                assert stats["graph/journal_restore"] == int(
                    mode == "journal" and field != 2
                )
                bucket = counts.setdefault(mode, dict(restored=0, snapshots=0, calls=0))
                bucket["restored"] += stats["graph/journal_restore"]
                bucket["snapshots"] += stats["graph/journal_snapshot"]
                bucket["calls"] += stats["compiler/score_epilogue"]
    assert all(g.replays == n for g in graphs.values())
    return dict(
        dtype=str(dtype), seed=seed, valid=n, rejected=n, lengths=lengths, modes=counts
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--repeat", type=int, default=400)
    p.add_argument("--seed", type=int, default=30287)
    p.add_argument("--views", action="store_true")
    args = p.parse_args()
    assert __debug__ and torch.backends.mps.is_available()
    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    assert args.repeat >= 4
    torch.set_num_threads(1)
    report = dict(software=runtime_info(torch), views=args.views, rows=[])
    for i, dtype in enumerate((torch.float32, torch.float16, torch.bfloat16)):
        row = stress(args.repeat, dtype, args.seed + i, args.views)
        print("CHECK", row, flush=True)
        report["rows"].append(row)
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
