"""Measure how many dependent value reads to schedule at once."""

from pathlib import Path
import json
import sys
import torch
import intervals
from validation.round131.sweep import run_pair


@torch.no_grad()
def run():
    torch.manual_seed(133)
    cases = []
    original = intervals.frozen
    for h, g, n, d, t in (
        (14, 2, 4097, 64, 7),
        (16, 8, 2049, 128, 2),
        (32, 4, 1537, 64, 4),
        (16, 4, 4096, 96, 4),
        (32, 4, 8193, 128, 8),
    ):
        q = torch.randn(1, h, 1, d, device="mps")
        k, v = [torch.randn(1, g, n, d, device="mps") for _ in range(2)]
        ref = intervals.launch(q, k, v, intervals.build("base", d, t, n), t)
        gold = ref()
        runs = {}
        for factor in (2, 4, 8, 16, 32):

            def source(name):
                src = original(name)
                if name == "query_tile":
                    src = src.replace(
                        "for(uint t=0;t<count;t++)",
                        f"#pragma clang loop unroll_count({factor})\n    for(uint t=0;t<count;t++)",
                    )
                return src

            intervals.frozen = source
            try:
                lib = intervals.build("base", d, t, n)
            finally:
                intervals.frozen = original
            op = intervals.launch(q, k, v, lib, t)
            runs[str(factor)] = run_pair(ref, op, 32, gold)
        print(
            h,
            g,
            n,
            d,
            {name: round(val.get("ratio", 0), 3) for name, val in runs.items()},
            flush=True,
        )
        cases.append(dict(heads=h, groups=g, length=n, width=d, tile=t, runs=runs))
    return dict(
        chip=torch.backends.mps.get_name(), torch=str(torch.__version__), cases=cases
    )


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as f:
        json.dump(run(), f, indent=2, allow_nan=False)
        f.write("\n")
