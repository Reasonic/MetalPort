"""Differential replay of interleaved view mutations with injected failures."""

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


class Windows(torch.nn.Module):
    def __init__(self, order):
        super().__init__()
        self.order = order

    def forward(self, bank, rows, cols, patch, flags, guards):
        # Keep each individual write race free. The different writes overlap.
        results = []
        for i, op in enumerate(self.order):
            if op == "rows":
                bank[:, 1::2][:, 1:129].index_copy_(1, rows, patch)
                bank[:, -130:-2].index_copy_(1, rows, patch + 1)
            elif op == "cols":
                bank.transpose(1, 2)[:, 2:258:2].index_copy_(1, cols, patch - 1)
            elif op == "mask":
                bank[:, 7:135, ::2].masked_fill_(flags, -3)
            elif op == "scatter":
                ids = cols[None, :, None].expand_as(patch)
                bank[:, 2:258:2].scatter_(1, ids, patch + 3)
            elif op == "view":
                bank.view(bank.shape[0], 130, 2, 260)[:, :, 1].index_copy_(
                    1, rows, patch
                )
            elif op == "advanced":
                bank[:, 1:129][:, cols - 128] = patch
            else:
                raise AssertionError(op)
            results.append(bank.index_select(1, guards[i]))
        return (*results, bank[:, 0])


@torch.inference_mode()
def check(dtype, seed, repeats):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    order = ["rows", "cols", "mask", "scatter", "view", "advanced"]
    rng.shuffle(order)
    net = Windows(order).eval()
    b = Dim("batch", min=1, max=4)
    t = Dim("length", min=1, max=128)

    def inputs(batch, length):
        def rows():
            if rng.randrange(2):
                return torch.randperm(128, device="mps")[:length].clone()
            return torch.arange(length, device="mps") + rng.randrange(129 - length)

        return (
            torch.randn(batch, 260, 260, device="mps", dtype=dtype),
            rows(),
            rows(),
            torch.randn(batch, length, 260, device="mps", dtype=dtype),
            torch.rand(batch, 128, 130, device="mps") < rng.random(),
            torch.randint(260, (len(order), 2), device="mps"),
        )

    graph = capture_dynamic(
        net,
        inputs(2, 5),
        ({0: b}, {0: t}, {0: t}, {0: b, 1: t}, {0: b}, {}),
        mutable_inputs=(0,),
        state_mode="journal",
    )
    lengths = (1, 2, 7, 31, 63, 64, 65, 97, 127, 128)
    with session("mps") as stats:
        for i in range(repeats):
            batch = rng.randint(1, 4)
            args = inputs(batch, rng.choice(lengths) if i % 2 else rng.randint(1, 128))
            bank = args[0]
            before = bank.clone()
            invalid = args[-1].clone()
            invalid[i % len(order), rng.randrange(2)] = rng.choice((-1, 260, 2**40))
            try:
                graph.replay(*args[:-1], invalid)
            except Unsupported as exc:
                assert "index" in str(exc).lower()
            else:
                raise AssertionError(("accepted bad index", seed, i))
            assert torch.equal(bank, before), ("rollback", seed, i, order)
            expected = net(before, *args[1:])
            actual = graph.replay(*args)
            assert torch.equal(bank, before), ("retry", seed, i, order)
            bank.zero_()
            assert all(torch.equal(x, y) for x, y in zip(actual, expected, strict=True))
        assert stats["graph/journal_restore"] == graph.replays == repeats
        assert stats["graph/journal_view"] >= 2 * repeats
        return dict(
            seed=seed,
            order=order,
            dtype=str(dtype),
            rejected=repeats,
            exact=graph.replays,
            restored=stats["graph/journal_restore"],
            snapshots=stats["graph/journal_snapshot"],
            views=stats["graph/journal_view"],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=47122)
    parser.add_argument("--orders", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=128)
    args = parser.parse_args()
    assert __debug__ and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    assert args.repeat >= 6 and args.orders > 0 and torch.backends.mps.is_available()
    torch.set_num_threads(1)
    data = dict(software=runtime_info(torch), rows=[])
    for i in range(args.orders):
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            row = check(dtype, args.seed + i, args.repeat)
            data["rows"].append(row)
            print(row, flush=True)
            args.out.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
