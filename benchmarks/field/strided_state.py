"""Replay interleaved and planar key/value storage with failure injection."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random

import torch
from torch.export import Dim
from metalport.benchmark import runtime_info
from metalport.graph import capture_dynamic
from metalport.runtime import Unsupported, session


class Cache(torch.nn.Module):
    """Store active keys and values in two noncontiguous views of one state."""

    def __init__(self, capacity, heads, width, pad, layout):
        super().__init__()
        self.heads = heads
        self.width = width
        pitch = width + pad
        if layout == "channel":
            self.stride = (heads * pitch * 2, pitch * 2, 2)
            self.separation = 1
        elif layout == "head":
            self.stride = (heads * pitch * 2, pitch * 2, 1)
            self.separation = pitch
        elif layout == "time":
            self.stride = (pitch, capacity * pitch, 1)
            self.separation = capacity * heads * pitch
        elif layout == "plane":
            self.stride = (heads * pitch, pitch, 1)
            self.separation = capacity * heads * pitch
        else:
            raise ValueError(layout)
        self.storage = 2 * capacity * heads * pitch + 3

    def forward(self, bank, updates, read):
        shape = (updates.shape[0], self.heads, self.width)
        key = bank.as_strided(shape, self.stride, 3)
        value = bank.as_strided(shape, self.stride, 3 + self.separation)
        key.copy_(updates[:, 0])
        value.copy_(updates[:, 1])
        # Revisit part of the first write before a possible late failure.
        key.transpose(1, 2)[:, ::2].add_(1)
        return key.index_select(0, read), value, key


@torch.inference_mode()
def check(layout, dtype, seed, repeat, capacity=129, heads=4, width=16, pad=2):
    net = Cache(capacity, heads, width, pad, layout).eval()
    rng = random.Random(seed)
    torch.manual_seed(seed)
    size = Dim("tokens", min=1, max=capacity)

    def values(length):
        return torch.randint(-16, 16, (length, 2, heads, width)).to(dtype)

    def args(backing, source, query):
        return backing[: net.storage], source.to("mps"), query.to("mps")

    init = torch.zeros(net.storage + 7, dtype=dtype, device="mps")
    graph = capture_dynamic(
        net,
        args(init, values(3), torch.tensor([0, 1])),
        ({}, {0: size}, {}),
        mutable_inputs=(0,),
        state_mode="journal",
    )
    with session("mps") as counts:
        for j in range(repeat):
            length = (1, capacity, rng.randint(1, capacity))[j % 3]
            cpu = torch.randint(-16, 16, (net.storage + 7,)).to(dtype)
            gpu = cpu.to("mps")
            src = values(length)
            query = torch.tensor([0, length - 1], dtype=torch.long)
            invalid = query.clone()
            invalid[j % 2] = rng.choice((-1, length, 2**40))
            try:
                graph.replay(*args(gpu, src, invalid))
            except Unsupported as exc:
                assert "index out of bounds" in str(exc)
            else:
                raise AssertionError("Bad index accepted")
            assert torch.equal(cpu, gpu.cpu()), ("rollback", j)
            expected = net(cpu[: net.storage], src, query)
            result = graph.replay(*args(gpu, src, query))
            assert torch.equal(cpu, gpu.cpu()), ("state", j)
            for actual, gold in zip(result, expected, strict=True):
                assert torch.equal(gold, actual.cpu())
                assert not torch._C._overlaps(gpu, actual)
        assert counts["graph/checked_state_view"] == repeat * 4
        assert counts["graph/journal_restore"] == repeat
    return dict(
        layout=layout,
        dtype=str(dtype),
        seed=seed,
        capacity=capacity,
        heads=heads,
        width=width,
        pad=pad,
        valid=repeat,
        restored=repeat,
        views=counts["graph/checked_state_view"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeat", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20050213)
    parser.add_argument("--sets", type=int, default=2)
    a = parser.parse_args()
    if (
        not __debug__
        or a.repeat < 3
        or a.sets < 1
        or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
    ):
        parser.error(
            "Requires assertions, at least three trials per set and no MPS fallback"
        )
    torch.set_num_threads(1)
    info = runtime_info(torch)
    records = []
    totals = Counter()
    rng = random.Random(a.seed)
    for i in range(a.sets):
        for layout in ("head", "plane", "time", "channel"):
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                row = check(
                    layout,
                    dtype,
                    a.seed + len(records),
                    a.repeat,
                    rng.choice((31, 64, 129, 193)),
                    rng.choice((2, 3, 4, 8)),
                    rng.choice((8, 16, 32, 48, 64)),
                    rng.choice((0, 1, 2, 7)),
                )
                totals.update({k: row[k] for k in ("valid", "restored", "views")})
                records.append(row)
                print(len(records), row, flush=True)
    assert runtime_info(torch) == info
    a.output.write_text(
        json.dumps(
            dict(software=info, implicit_fallback=False, rows=records, totals=totals),
            indent=2,
        )
        + "\n"
    )
    print(dict(totals))
