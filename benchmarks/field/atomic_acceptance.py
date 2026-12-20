"""Probe translation on the exact same Triton and cubin inputs in two checkouts.

Run once per checkout and PyTorch environment. This probes compiler acceptance
only. See scatter_run and atomic_images for execution and rollback checks on MPS.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import torch

from metalport.benchmark import runtime_info
from metalport.compiler.sass import translate
from metalport.compiler.session import TritonKernel
from metalport.runtime import Unsupported


def probe(files, count, compile_one):
    files = sorted(files)
    if len(files) != count:
        raise ValueError(f"Expected {count} files, found {len(files)}")
    outcomes = Counter()
    digests = []
    for path in files:
        raw = path.read_bytes()
        digests.append(sha256(raw).hexdigest())
        try:
            compile_one(raw)
        except Unsupported as exc:
            outcomes[str(exc).splitlines()[0][:85]] += 1
        else:
            outcomes["accepted"] += 1
    digest = sha256("".join(sorted(digests)).encode()).hexdigest()
    return dict(outcomes=outcomes, sha256=digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scatter", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = dict(
        software=runtime_info(torch),
        scatter=probe(
            args.scatter.glob("*.json"), 45, lambda raw: TritonKernel(json.loads(raw))
        ),
        images=probe(args.images.glob("*/*.cubin"), 143, translate),
    )
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    for family in ("scatter", "images"):
        print(family, report[family]["outcomes"])


if __name__ == "__main__":
    main()
