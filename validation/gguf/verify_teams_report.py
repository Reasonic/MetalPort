"""Bind the selected four-row Q5 screen to the live requests and target audits."""

import argparse
import json
from pathlib import Path

from metalport.gguf import backend

from .build_verify_teams import MODES
from .expert_report import pair
from .replay_prune_report import METAL, audit, stats

CASES = {
    "q5four",
    "q5tail",
    "q5short",
    "q6four",
    "q6wide",
    "q6small",
    "q6hidden",
    "q6tail",
}


def check_screen(screen, metal_hash):
    rounds = screen["rounds"]
    if (
        screen["suite"] != "verify-teams"
        or rounds < 4
        or rounds % 2
        or screen["failures"]
        or set(screen["outputs"]) != CASES
        or set(screen["metal_sha256"]) != set(MODES)
        or screen["metal_sha256"]["q5four"] != metal_hash
        or any(
            len(screen["samples_ms"][mode]) != rounds
            or any(set(row) != CASES for row in screen["samples_ms"][mode])
            for mode in MODES
        )
    ):
        raise ValueError("Incomplete verifier screen or mismatched candidate")


def case(control, runtime, fixture, original, candidate, raw, trace):
    selected_hash = backend.sha(runtime / METAL)
    matched = pair(original, candidate, backend.sha(control / METAL), selected_hash)
    for name, root in (("control", control), ("candidate", runtime)):
        row = matched[name]
        for field, file in (
            ("llama_sha256", "libllama.1.dylib"),
            ("common_sha256", "libllama-common.1.dylib"),
            ("server_sha256", "llama-server"),
        ):
            if row[field] != backend.sha(root / file):
                raise ValueError("Unexpected runtime")
    records = [
        stats(
            matched[name],
            path.with_suffix(".server.log").read_text(),
            expert=True,
            dense=False,
            stage="all",
        )
        for name, path in (("control", original), ("candidate", candidate))
    ]
    result = audit(runtime, fixture, raw, trace)
    if "loaded kernel_mul_mv_q5_K_f32_team_nsg=2_" not in trace.read_text():
        raise ValueError("Missing four-row Q5 pipeline")
    if any(
        result[key] != matched["candidate"][key]
        for key in ("metal_sha256", "model_sha256", "input_sha256")
    ):
        raise ValueError("Mismatched target audit")
    return dict(
        control=records[0],
        candidate=records[1],
        target_audit=result,
        q5_pipeline_loaded=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("screen", "control", "runtime", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--case", nargs=5, action="append", type=Path, required=True)
    args = p.parse_args()
    check_screen(json.loads(args.screen.read_text()), backend.sha(args.runtime / METAL))
    results = [case(args.control, args.runtime, *values) for values in args.case]
    if [r["target_audit"]["prompt_n"] for r in results] != [16384, 32768]:
        raise ValueError("Expected both long workloads")
    with args.out.open("x") as out:
        json.dump(
            dict(screen_sha256=backend.sha(args.screen), results=results),
            out,
            indent=2,
            allow_nan=False,
        )
        out.write("\n")
