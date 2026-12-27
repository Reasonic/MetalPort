"""Screen Q5_K layouts and mixed-format schedules using the pinned Metal probes."""

import argparse
import json
import os
from pathlib import Path
from statistics import geometric_mean
from unittest.mock import patch

from . import build_q5_joint_layout as joint, build_q5_planes as planes
from .screen_schedules import screen

KEYS = {
    "q5-edges": ("full", "partial", "medium"),
    "q5-transfer": ("expand", "mid", "both_edges", "long"),
    "verify-q5": ("large", "deep", "shallow", "eight"),
    "q5-repeat": ("four", "eight", "eight_aligned", "four_odd"),
    "mixed-projection": ("query", "kv", "gate", "unequal", "both"),
}


def rank(trials, *, prefix="", joint_final=False):
    """Normalize to the control of each round set and skip any failed variant."""
    if not trials:
        raise ValueError("Empty projection search")
    modes = set.intersection(*(set(t["median_ms"]) for t in trials))
    if "control" not in modes:
        raise ValueError("Missing control")
    scores = []
    for mode in modes - {"control", "plan"}:
        if not mode.startswith(prefix):
            continue
        ratios = []
        hashes = set()
        for trial in trials:
            times = trial["median_ms"]
            hashes.add(trial["metal_sha256"][mode])
            if mode in trial["failures"]:
                raise ValueError("Incomplete variant")
            for key in KEYS[trial["suite"]]:
                if joint_final and key in ("shallow", "eight_aligned"):
                    continue
                ratios.append(times[mode][key] / times["control"][key])
        if len(hashes) != 1:
            raise ValueError("Candidate changed between probes")
        scores.append((geometric_mean(ratios), mode))
    return sorted(scores)


def run(root, out, suite):
    out.mkdir(parents=True, exist_ok=False)

    def test(name, suite, rounds, modes=None):
        result = screen(root, suite, rounds, modes_override=modes)
        with (out / (name + ".json")).open("x") as f:
            json.dump(result, f, allow_nan=False)
        return result

    if suite == "mixed":
        return rank([test("mixedcheck", "mixed-projection", 6)])
    # The test buffers are owned by the probe, with weights kept immutable
    # between graph submissions. The engine strips this environment option.
    with patch.dict(os.environ, MP_SYNTHETIC_Q5="1"):
        if suite == "planes":
            rows = []
            for i in range(0, len(planes.MODES) - 1, 6):
                modes = ("control", "reorder4", *planes.MODES[i + 1 : i + 7])
                rows.extend(
                    rank(
                        [
                            test(f"split-{i}-{s}", s, 4, modes)
                            for s in ("verify-q5", "q5-repeat")
                        ],
                        prefix="split",
                    )
                )
            return sorted(rows)
        rows = []
        for i in range(0, len(joint.MODES) - 1, 9):
            modes = ("control", "pitch128", *joint.MODES[i + 1 : i + 10])
            rows.extend(
                rank([test(f"wave-{i}", "q5-edges", 4, modes)], prefix="joint5_")
            )
        if not rows:
            raise ValueError("No exact Q5 prompt candidates")
        shortlist = ("control", *(mode for _, mode in sorted(rows)[:10]))
        return rank(
            [
                test("final5-" + s, s, 6, shortlist)
                for s in ("q5-transfer", "q5-edges", "verify-q5", "q5-repeat")
            ],
            joint_final=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("mixed", "planes", "joint"))
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.root.resolve(), args.out, args.suite), allow_nan=False))
