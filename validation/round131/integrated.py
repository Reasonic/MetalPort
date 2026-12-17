"""Measure the installed projection route, including per-call Python dispatch."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn.functional import linear
import metalport
from metalport.benchmark import runtime_info
from metalport.linear_cache import LinearCache
from sweep import CASES, load_weights, verify_files


def paired(w, batch, biased, repetitions):
    m, k = w.shape
    bias = torch.nn.Parameter(torch.randn(m, device="mps")) if biased else None
    # Use a new aligned view on each trial, with an untouched leading vector.
    times = [[], []]
    cache = LinearCache()
    sync = torch.mps.synchronize
    for trial in range(8):
        x = torch.randn(batch + 1, k, device="mps")[1:]
        gold = linear(x, w, bias)
        for fast in (False, True) if trial % 2 == 0 else (True, False):
            with (
                metalport.enable(pack_linear=cache) if fast else nullcontext()
            ) as state:
                sync()
                start = perf_counter()
                for _ in range(repetitions):
                    y = linear(x, w, bias)
                sync()
                elapsed = 1e6 * (perf_counter() - start) / repetitions
            if fast:
                assert state.counts["linear/packed"] == repetitions - int(trial == 0)
            assert torch.equal(y.view(torch.int32), gold.view(torch.int32))
            if trial >= 2:
                times[fast].append(elapsed)
    before, after = map(median, times)
    return dict(
        exact=True,
        base_us=before,
        candidate_us=after,
        ratio=before / after,
        wins=sum(a > b for a, b in zip(*times)),
        extra_bytes=cache.nbytes,
    )


@torch.no_grad()
def run():
    verify_files()
    torch.manual_seed(131)
    torch.set_num_threads(1)
    cases = []
    for name, key in CASES:
        w = torch.nn.Parameter(load_weights(name, key).float())
        reps = 4 if w.numel() > 50_000_000 else 32
        runs = {}
        for batch in (1, 2, 4, 8):
            for biased in (False, True):
                label = f"{'bias' if biased else 'plain'}_{batch}"
                runs[label] = paired(w, batch, biased, reps)
        print(name, key, {k: round(v["ratio"], 3) for k, v in runs.items()}, flush=True)
        cases.append(
            dict(model=name, key=key, shape=list(w.shape), repetitions=reps, runs=runs)
        )
        del w
    return dict(
        chip=torch.backends.mps.get_name(),
        software=runtime_info(torch),
        baseline="native MPS",
        cases=cases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output file")
    report = run()
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
