"""Run the pinned CUDA panel on your Mac, with direct and CuPy launch checks."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from benchmarks.field.corpus import LOCK, RESERVE, cases
from benchmarks.field.verify import launches, runtime


def run(path, command, *args):
    # Use a fresh process for each path so compiled plans are not carried over.
    invocation = [sys.executable]
    if sys.flags.safe_path:
        invocation.append("-P")
    invocation.extend(["-B", "-m", "benchmarks.field." + command, str(path), *args])
    result = subprocess.run(
        invocation, env=dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="0")
    )
    if result.returncode not in (0, 1) or not path.is_file():
        raise RuntimeError(f"{command} stopped before completing {path.name}")
    return json.loads(path.read_bytes())


def report(dest, fetch, both):
    sha = None
    summary = {}
    passed = True
    for reserve in [False, True] if both else [False]:
        flag = ["--reserve"] if reserve else []
        panel = "reserve" if reserve else "primary"
        lock = RESERVE if reserve else LOCK
        print(f"Building {panel} panel", flush=True)
        builds = run(
            dest / (panel + "-build.json"),
            "run",
            *flag,
            *(["--fetch"] if fetch else []),
        )
        sha = runtime(builds, sha)
        assert builds["manifest"] == lock
        for i, (expected, actual) in enumerate(
            zip(cases(reserve), builds["rows"], strict=True)
        ):
            assert actual["id"] == i and actual["program"] == expected["program"]
        totals = {"build": sum(row["compiled"] for row in builds["rows"])}
        for api in ("direct", "cupy"):
            name = panel + "-" + api
            print(f"Checking {name}", flush=True)
            data = run(
                dest / (name + ".json"),
                "numerical",
                *flag,
                *(["--cupy"] if api == "cupy" else []),
            )
            runtime(data, sha)
            assert data["manifest"] == lock and data["cupy"] == (api == "cupy")
            good = {
                (r["id"], r["variant"])
                for r in data["rows"]
                if r["passed"] and not r.get("negative")
            }
            bad = {r["id"] for r in data["rows"] if not r["passed"]}
            totals[api] = sum(
                i not in bad and (i, 0) in good and (i, 1) in good for i in range(200)
            )
            if totals[api] == 200:
                launches(name, lock, api == "cupy", sha, root=dest)
        print(panel, *(f"{k} {n}/200" for k, n in totals.items()), flush=True)
        passed &= all(n == 200 for n in totals.values())
        summary[panel] = dict(manifest=lock, counts=totals)
    result = dict(
        software=builds["software"],
        implicit_fallback=False,
        panels=summary,
        passed=passed,
    )
    (dest / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Report", dest / "summary.json")
    return passed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--both", action="store_true", help="Include the separate reserve panel"
    )
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Download missing pinned sources after review",
    )
    p.add_argument("--output", type=Path, default=Path("outputs/field/replays"))
    a = p.parse_args()
    if not __debug__:
        p.error("Run with assertions enabled")
    a.output.mkdir(exist_ok=True, parents=True)
    dest = Path(tempfile.mkdtemp(prefix="run-", dir=a.output))
    print("Saving results in", dest, flush=True)
    if not report(dest, a.fetch, a.both):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
