"""Time the same dynamic top-k graph with and without selected-value fusion."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from torch.export import Dim

from benchmarks.field.routed import selected
from metalport.benchmark import runtime_info
from metalport.graph import capture_dynamic
from metalport.runtime import session


class Mix(torch.nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, scores, values):
        return selected(scores, values, self.k, "weighted")


def trial(batch, rows, keys, k, width):
    net = Mix(k).eval()
    dim = Dim("rows", min=2, max=rows)
    values = torch.randn(batch, keys, width, device="mps")
    args = torch.randn(batch, rows // 2, keys, device="mps"), values
    graphs = [
        capture_dynamic(net, args, ({1: dim}, {}), fuse_attention=f)
        for f in (False, True)
    ]
    assert [g.fusions for g in graphs] == [0, 1]
    timings = [[], []]
    errors = []
    with session("mps") as counts:
        for j in range(25):
            scores = torch.randn(batch, rows, keys, device="mps")
            torch.mps.synchronize()
            outputs = [None, None]
            for i in (j % 2, 1 - j % 2):
                start = perf_counter_ns()
                outputs[i] = graphs[i].replay(scores, values)
                elapsed = (perf_counter_ns() - start) * 1e-6
                if j >= 5:
                    timings[i].append(elapsed)
            (ref, ix), (result, ids) = outputs
            assert torch.equal(ids, ix)
            torch.testing.assert_close(ref, result, rtol=4e-5, atol=5e-6)
            errors.append(float((result - ref).abs().max()))
        assert counts["compiler/selected_attention"] == 25
    slow, fast = map(median, timings)
    return dict(
        batch=batch,
        rows=rows,
        keys=keys,
        k=k,
        width=width,
        max_abs=max(errors),
        unfused_ms=timings[0],
        fused_ms=timings[1],
        median_ms=[slow, fast],
        ratio=slow / fast,
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    assert (
        __debug__
        and torch.backends.mps.is_available()
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    )
    torch.manual_seed(33712)
    rows = []
    for shape in (
        (2, 16, 128, 4, 384),
        (4, 128, 512, 16, 128),
        (4, 256, 1024, 32, 128),
        (4, 512, 1024, 64, 64),
    ):
        r = trial(*shape)
        print(shape, r["median_ms"], r["ratio"], flush=True)
        rows.append(r)
    a.output.write_text(
        json.dumps(
            dict(software=runtime_info(torch), implicit_fallback=False, rows=rows),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
