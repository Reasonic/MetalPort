"""Require unchanged prompt and verifier coverage in the IQ4 placement comparison."""

import argparse
from pathlib import Path
import json

from .tiled_report import counts, read_pair, replacements, reservations
from .verify_selected_report import server_count, check


def coverage(row, log):
    return dict(
        copies=counts(log.splitlines()),
        convolutions=replacements(log),
        targets=server_count(row, log),
    )


def pair(a, b, control_hash, selected_hash):
    report = read_pair(a, b, False)
    logs = [p.with_suffix(".server.log").read_text() for p in (a, b)]
    base = report["control"]
    new = report["candidate"]
    if base["metal_sha256"] != control_hash or new["metal_sha256"] != selected_hash:
        raise ValueError("Libraries do not match the scheduled kernel comparison")
    reference = coverage(base, logs[0])
    if not reference["convolutions"] or coverage(new, logs[1]) != reference:
        raise ValueError("Different prompt or verifier coverage")
    report.update(reference)
    report["metal_reservations"] = [reservations(log) for log in logs]
    return report


def audit(oracle, lib, fixture, trial, log):
    trace = log.read_text()
    if "loaded kernel_mul_mv_id_iq4_xs_f32_banks_" not in trace:
        raise ValueError("Missing paired IQ4 pipeline")
    r = check(fixture, oracle, json.loads(trial.read_text()), trace, lib)
    if not r["all_logits_bitwise"] or r["diagnostic"]["first_mismatch_1based"]:
        raise ValueError("Changed scores or token IDs")
    r["paired_pipeline_loaded"] = True
    return r


def compare_states(check, references):
    previous = next(
        (r for r in references if r["input_sha256"] == check["input_sha256"]), None
    )
    if previous is None or previous["model_sha256"] != check["model_sha256"]:
        raise ValueError("Unmatched checkpoint reference")
    before, after = previous["diagnostic"], check["diagnostic"]
    states = {str(k): v for k, v in after["states"].items()}
    if (
        not previous["all_logits_bitwise"]
        or before["logits_sha256"] != after["logits_sha256"]
        or any(r["width"] != 4 or r["forced"] != 3 for r in (before, after))
        or set(states) != {"0", "1", "3", "6", "1023"}
        or states != before["states"]
    ):
        raise ValueError("Changed score or serialized state after rejection")
    check["state_reference_metal_sha256"] = previous["metal_sha256"]
    check["matching_state_positions"] = sorted(map(int, states))


def summarize(screen, checks, pairs):
    if screen["failures"] or screen["rounds"] < 2 or not checks or not pairs:
        raise ValueError("Missing or failed checks")
    hashes = screen["metal_sha256"]
    if any(c["metal_sha256"] != hashes["eight"] for c in checks):
        raise ValueError("Score audit used a different candidate")
    if any(
        len(screen["samples_ms"][name]) != screen["rounds"]
        for name in ("fused", "eight")
    ):
        raise ValueError("Incomplete kernel comparison")
    verified = {c["input_sha256"] for c in checks}
    if len(verified) != len(checks):
        raise ValueError("Duplicate score checks")
    comparisons = [pair(a, b, hashes["fused"], hashes["eight"]) for a, b in pairs]
    for comparison in comparisons:
        if comparison["candidate"]["model_sha256"] != checks[0]["model_sha256"]:
            raise ValueError("Unexpected weights")
        comparison["full_score_audit"] = (
            comparison["candidate"]["input_sha256"] in verified
        )
    if not verified.issubset({p["candidate"]["input_sha256"] for p in comparisons}):
        raise ValueError("Missing server trial for an audited prompt")
    return dict(
        protocol="One fresh pair per input with the same model, runtime and draft settings. Wall time excludes loading.",
        checks=checks,
        pairs=comparisons,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("oracle", "screen", "lib", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--case", type=Path, action="append", nargs=3, required=True)
    parser.add_argument("--pair", type=Path, action="append", nargs=2, required=True)
    args = parser.parse_args()
    oracle = json.loads(args.oracle.read_text())
    checks = [audit(oracle, args.lib, *case) for case in args.case]
    states = json.loads(args.states.read_text())
    for row in checks:
        compare_states(row, states)
    report = summarize(json.loads(args.screen.read_text()), checks, args.pair)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
