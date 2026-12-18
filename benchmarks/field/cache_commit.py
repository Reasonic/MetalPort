"""Time repeated updates of a packed K/V buffer, independently of attention."""

import argparse
import json
import os
from pathlib import Path
import statistics
import time

import torch
from torch.export import Dim

from metalport.benchmark import runtime_info
from metalport.graph import capture_dynamic
from metalport.runtime import Unsupported, session


class Store(torch.nn.Module):
    def __init__(self, layers, derive):
        super().__init__()
        self.layers = layers
        self.derive = derive

    def forward(self, ids, patch, cache):
        for layer in range(self.layers):
            if self.derive:
                counter = ids[:1].clone()
                positions = torch.arange(ids.size(0), device=ids.device) + counter
                counter.add_(ids.size(0))
            else:
                positions = ids
            for kind in range(2):
                cache[layer, kind].index_copy_(2, positions, patch[layer, kind])
        return cache[-1, 1]


def case(layers, heads, width, cap, derive, steps, journal=False):
    device = "mps"

    def data(b, n, offset):
        ids = torch.arange(offset, offset + n, device=device)
        patch = torch.randn(layers, 2, b, heads, n, width, device=device)
        return ids, patch

    cache = torch.zeros(layers, 2, 1, heads, cap, width, device=device)
    example = torch.zeros(layers, 2, 2, heads, cap, width, device=device)
    ref = cache.clone()
    b = Dim("batch", min=1, max=3)
    seq = Dim("queries", min=1, max=96)
    net = Store(layers, derive).eval()
    g = capture_dynamic(
        net,
        (*data(2, 4, 1), example),
        ({0: seq}, {2: b, 4: seq}, {2: b}),
        mutable_inputs=(2,),
        **({"state_mode": "journal"} if journal else {}),
    )
    samples = {"eager": [], "replay": []}

    def measure(i, n):
        args = data(1, n, (17 * i + 3) % (cap - n + 1))
        torch.mps.synchronize()
        for route in ("eager", "replay") if i % 2 == 0 else ("replay", "eager"):
            before = time.perf_counter_ns()
            if route == "eager":
                expected = net(*args, ref)
                torch.mps.synchronize()
            else:
                actual = g.replay(*args, cache)
            elapsed = (time.perf_counter_ns() - before) * 1e-6
            if i >= 0:
                samples[route].append(elapsed)
        assert torch.equal(actual, expected)
        assert torch.equal(cache, ref)

    # Include wide writes, singletons and a change of batch before timing.
    change = data(2, 4, 1)
    expect = example.clone()
    assert torch.equal(g.replay(*change, example), net(*change, expect))
    assert torch.equal(example, expect)
    for n in (96, 3, 1, 1, 1):
        measure(-1, n)
    with session("mps") as stats:
        for i in range(steps):
            measure(i, 1)
    for start in (-1, cap):
        try:
            g.replay(*data(1, 1, start), cache)
        except Unsupported:
            assert torch.equal(cache, ref)
        else:
            raise AssertionError("Invalid position accepted")
    assert g.replays == steps + 6
    return dict(
        layers=layers,
        heads=heads,
        width=width,
        capacity=cap,
        derived=derive,
        bytes=cache.nbytes,
        checks=g.checked_indices,
        partial=stats["graph/partial_commit"],
        slices=stats["graph/slice_update"],
        journal_snapshots=stats["graph/journal_snapshot"],
        median_ms={k: statistics.median(v) for k, v in samples.items()},
        samples_ms=samples,
        replays=g.replays,
        rejected=2,
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--seed", type=int, default=71882)
    p.add_argument("--journal", action="store_true")
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    assert (
        __debug__
        and torch.backends.mps.is_available()
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
        and args.steps >= 8
    )
    torch.set_num_threads(1)
    report = dict(
        software=runtime_info(torch),
        steps=args.steps,
        seed=args.seed,
        reverse=args.reverse,
        rows=[],
    )
    cases = [(12, 4, 64, 128), (24, 8, 64, 512), (32, 4, 128, 1024), (24, 16, 64, 1024)]
    configs = [(*case, derived) for case in cases for derived in (False, True)]
    for i in reversed(range(len(configs))) if args.reverse else range(len(configs)):
        torch.manual_seed(args.seed + i)
        result = case(*configs[i], args.steps, args.journal)
        report["rows"].append(result)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(
            "CHECK",
            i,
            result["checks"],
            result["partial"],
            result["median_ms"],
            flush=True,
        )


if __name__ == "__main__":
    main()
