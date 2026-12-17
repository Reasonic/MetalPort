"""Compare v0.29 and compact projections on the same pretrained models."""

import argparse
import json
import os
from pathlib import Path

import torch
from validation.round130.compare import SIZES, release_class, run

SOURCES = {
    "linear_cache.py": "6776491288d49c49789ddd812e408df5c6310edcde7666f36ad690b7fbf7e8a9",
    "linear_cache.metal": "3ab903fd12f99360b925e799d54fe99e365634d1a8bf8371c105106ea41b4f78",
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=SIZES)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if (
        not __debug__
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
        or args.out.exists()
    ):
        parser.error(
            "Enable assertions, disable MPS fallback and choose a fresh output file"
        )
    torch.set_num_threads(1)
    result = run(
        args.model,
        release_class(args.baseline, SOURCES),
        sources=SOURCES,
        baseline="v029",
        candidate="compact",
    )
    with args.out.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
