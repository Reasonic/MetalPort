"""Replay the 30 focused cases from the repository root in isolated interpreters."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from validation.round144.fetch import inputs

GROUPS = (
    "points",
    "sampling",
    "bev",
    "atomics",
    "sparse",
    "completion",
    "harmonics",
    "objects",
    "losses",
    "decoders",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--worker",
        type=Path,
        help="Trusted Triton compiler worker (defaults to the round 121 offline worker)",
    )
    args = parser.parse_args()
    if not __debug__ or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        parser.error("Enable assertions and set PYTORCH_ENABLE_MPS_FALLBACK=0")
    inputs()
    import metalport
    import torch
    from metalport.benchmark import runtime_info

    dest = args.dest
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "runtime.log").write_text(
        str(metalport.__file__) + "\n" + json.dumps(runtime_info(torch)) + "\n"
    )
    for case in GROUPS:
        extra = (
            [sys.executable, str(args.worker)]
            if args.worker and case == "losses"
            else []
        )
        for mode in ("source", "dynamic"):
            cmd = [
                sys.executable,
                "-B",
                str(Path(__file__).with_name(case + ".py")),
                mode,
                str(dest),
                *extra,
            ]
            log = dest / f"{case}-{mode}.log"
            with log.open("w") as f:
                subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT)
            print(case, mode, "passed", flush=True)


if __name__ == "__main__":
    main()
