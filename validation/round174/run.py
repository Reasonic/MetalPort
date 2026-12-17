"""Run the upstream checks and controlled interop cases in clean processes."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from validation.round174.fetch import inputs

GROUPS = ("neighborhood", "classify", "involution", "exchange", "launches", "windows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--native",
        action="store_true",
        help="Only rounds 195 and 196 on the verified native queue build",
    )
    args = parser.parse_args()
    if not __debug__ or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        parser.error("Enable assertions and set PYTORCH_ENABLE_MPS_FALLBACK=0")
    if not args.native:
        inputs()
    import metalport
    import torch
    from metalport.benchmark import runtime_info

    dest = args.dest
    dest.mkdir(parents=True, exist_ok=True)
    log = "native-runtime.log" if args.native else "runtime.log"
    (dest / log).write_text(
        str(metalport.__file__) + "\n" + json.dumps(runtime_info(torch)) + "\n"
    )
    for case in ("multiqueue",) if args.native else GROUPS:
        for mode in ("source", "dynamic"):
            cmd = [
                sys.executable,
                "-B",
                str(Path(__file__).with_name(case + ".py")),
                mode,
                str(dest),
            ]
            log = dest / f"{case}-{mode}.log"
            with log.open("w") as f:
                proc = subprocess.run(
                    cmd, stdout=f, stderr=subprocess.STDOUT, timeout=150
                )
            if (
                proc.returncode
                or "Traceback (most recent call last)" in log.read_text()
            ):
                raise RuntimeError(f"{log}\n{log.read_text()[-1300:]}")
            print(case, mode, "passed", flush=True)


if __name__ == "__main__":
    main()
