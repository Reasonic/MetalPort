"""Check isolated kernel variants and output-free draft replay against direct IDs."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from metalport.gguf import backend
from . import draft_report, expert_report, glu_report
from .build_replay_prune import STAGES
from .build_split_paths import MODES
from .tiled_report import reservations
from .verify_selected_report import check

METAL = "libggml-metal.1.dylib"


def replay_trace(log, mode):
    if log.count("new prompt,") != 1:
        raise ValueError("Expected one fresh request")
    builds = Counter()
    stage = ("off", *STAGES).index(mode)
    for line in log.split("new prompt,")[1].splitlines():
        if "MP_REPLAY_BUILD" not in line:
            continue
        match = re.fullmatch(r"MP_REPLAY_BUILD (\d+) (\d+) 0", line)
        if not match or not stage or int(match[1]) != stage:
            raise ValueError("Unexpected graph stage or nonzero output count")
        builds[match[2]] += 1
    if stage and not {"2044", "2048"} <= builds.keys():
        raise ValueError("Missing long replay")
    short = set(builds) - {"2044", "2048"}
    if (
        not short <= {"1", "2", "3", "4"}
        or ("4" in short) != (mode == "all")
        or (short and mode != "all")
    ):
        raise ValueError("Unexpected short replay")
    return builds


def stats(row, log, *, expert, dense, stage="off"):
    if (
        row["profile"] != backend.PROFILE + "+mtp3"
        or row["draft_start"]
        or row["draft_rows_requested"] != 65536
        or row["draft_head_shapes"] != [[65536, 248320]]
    ):
        raise ValueError("Different draft profile")
    calls = expert_report.coverage(row, log)
    if not calls["convolutions"]:
        raise ValueError("Expected replay convolution")
    return dict(
        **calls,
        **glu_report.block_coverage(
            log,
            row["sample"]["prompt_n"],
            calls["targets"],
            fused=expert,
            server=True,
            dense_enabled=dense,
            replay=stage,
        ),
        graph_builds=replay_trace(log, stage),
        reservations=reservations(log),
        trial=row,
    )


def split(root, files):
    if len(files) != len(MODES):
        raise ValueError("Require one file per split build")
    hashes = {mode: backend.sha(root / mode / METAL) for mode in MODES}
    if len(set(hashes.values())) != len(MODES):
        raise ValueError("Duplicate split builds")
    result = {}
    for mode, path in zip(MODES, files):
        if mode != "eight":
            expert_report.pair(files[0], path, hashes["eight"], hashes[mode])
        result[mode] = stats(
            json.loads(path.read_text()),
            path.with_suffix(".server.log").read_text(),
            expert=mode in ("expert", "selected"),
            dense=mode in ("dense", "selected"),
        )
    return result


def verify_pair(row, control):
    draft_report.check(row, control)
    if any(
        row[key] != control[key]
        for key in (
            "profile",
            "graph_widths",
            "draft_head_calls",
            "draft_head_shapes",
            "draft_rows_requested",
            "draft_start",
        )
    ) or any(
        row["sample"][key] != control["sample"][key]
        for key in ("draft_n", "draft_n_accepted", "predicted_n")
    ):
        raise ValueError("Different draft or verifier behavior")


def replay(runtime, files):
    modes = ("off", *STAGES) if len(files) == 5 else ("off", "all")
    if len(files) != len(modes):
        raise ValueError("Expected control plus all stages or final stage")
    control = json.loads(files[0].read_text())
    for field, name in (
        ("llama_sha256", "libllama.1.dylib"),
        ("metal_sha256", METAL),
        ("common_sha256", "libllama-common.1.dylib"),
        ("server_sha256", "llama-server"),
    ):
        if control[field] != backend.sha(runtime / name):
            raise ValueError("Runtime differs from benchmark")
    results = {}
    for mode, path in zip(modes, files):
        row = json.loads(path.read_text())
        verify_pair(row, control)
        current = stats(
            row,
            path.with_suffix(".server.log").read_text(),
            expert=True,
            dense=False,
            stage=mode,
        )
        if mode != "off" and any(
            current[k] != results["off"][k]
            for k in ("copies", "convolutions", "targets", "down_calls")
        ):
            raise ValueError("Unexpected change outside the draft graph")
        results[mode] = current
    return results


def audit(runtime, fixture, trial, trace):
    root = Path("evidence/qwen4")
    oracle = json.loads((root / "verification-logits.json").read_text())
    states = json.loads((root / "verification-replay-scores.json").read_text())
    log = trace.read_text()
    row = check(fixture, oracle, json.loads(trial.read_text()), log, runtime)
    if not row["all_logits_bitwise"] or row["diagnostic"]["first_mismatch_1based"]:
        raise ValueError("Changed scores or tokens")
    expert_report.compare_states(row, states)
    row.update(
        glu_report.block_coverage(
            log,
            row["prompt_n"],
            row["target_calls"],
            fused=True,
            server=False,
            dense_enabled=False,
        )
    )
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split_root", type=Path)
    p.add_argument("runtime", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--split", nargs=4, type=Path, required=True)
    p.add_argument("--reverse", nargs=4, type=Path, required=True)
    p.add_argument("--short", nargs=5, type=Path, required=True)
    p.add_argument("--long", nargs=2, type=Path, action="append", required=True)
    p.add_argument("--audit", nargs=3, type=Path, action="append", required=True)
    args = p.parse_args()
    paths = split(args.split_root, args.split)
    reverse = split(args.split_root, list(reversed(args.reverse)))
    if len({p.resolve() for p in args.split + args.reverse}) != 8:
        raise ValueError("Use eight independent runs")
    for mode in MODES:
        verify_pair(reverse[mode]["trial"], paths[mode]["trial"])
        if reverse[mode]["trial"] == paths[mode]["trial"]:
            raise ValueError("Duplicate timed result")
    runs = [replay(args.runtime, files) for files in [args.short, *args.long]]
    checks = [audit(args.runtime, *case) for case in args.audit]
    if [r["off"]["trial"]["sample"]["prompt_n"] for r in runs] != [
        4096,
        16384,
        32768,
    ] or len(checks) != 2:
        raise ValueError("Expected the three standard fixtures")
    if any(
        r["off"]["trial"]["model_sha256"] != checks[0]["model_sha256"] for r in runs
    ):
        raise ValueError("Different model weights")
    for r, c in zip(runs[1:], checks):
        t = r["all"]["trial"]
        if any(t[k] != c[k] for k in ("input_sha256", "model_sha256", "metal_sha256")):
            raise ValueError("Different audit fixture or kernel")
    verify_pair_fields = (
        "model_sha256",
        "input_sha256",
        "server_sha256",
        "common_sha256",
        "metal_sha256",
        "direct_tokens_sha256",
        "direct_output_sha256",
    )
    if any(
        paths["expert"]["trial"][k] != runs[1]["off"]["trial"][k]
        for k in verify_pair_fields
    ):
        raise ValueError("Different expert baseline")
    with args.output.open("x") as out:
        json.dump(
            dict(split=paths, reverse=reverse, replay=runs, target_audits=checks),
            out,
            indent=2,
            allow_nan=False,
        )
        out.write("\n")
