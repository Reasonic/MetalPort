"""Compare near-tied trigonometric peaks on two wheels using identical CPU references."""

import argparse
import json
import os
from pathlib import Path

import torch
from metalport.benchmark import runtime_info
from .gradients import check, config


def cases(group):
    if group == "mixed":
        for start, count, long in ((3370010, 400, False), (3373010, 100, True)):
            for seed in range(start, start + count):
                cfg = config(seed, decode=long)
                if cfg["mode"] == "gated":
                    yield seed, cfg
    else:
        for seed in range(8500210, 8500450):
            cfg = config(seed, decode=seed % 4 == 0)
            cfg["mode"] = "gated"
            yield seed, cfg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    assert __debug__ and torch.backends.mps.is_available()
    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    torch.set_num_threads(1)
    data = dict(software=runtime_info(torch), panels=[])
    for group in ("mixed", "held"):
        for double in (False, True):
            failures = []
            seeds = []
            for seed, cfg in cases(group):
                seeds.append(seed)
                cfg.update(precise_trig=double, peak=True)
                try:
                    check(cfg, seed, precise_scores=True)
                except AssertionError as exc:
                    failures.append(dict(seed=seed, error=str(exc)[:200]))
            data["panels"].append(
                dict(group=group, double=double, seeds=seeds, failures=failures)
            )
            print("CHECK", group, double, len(seeds), len(failures), flush=True)
            a.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
