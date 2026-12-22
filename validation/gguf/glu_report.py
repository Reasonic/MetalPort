"""Audit the combined Qwen4 gate and prompt experiment on the recorded fixtures."""

import argparse
from collections import Counter
import json
from pathlib import Path

from metalport.gguf import backend
from .expert_report import compare_states, pair
from .verify_selected_report import check


def coverage(log, prompt_n, targets, *, fused, server, draft_attention=True):
    """Check the exact dispatch mix of the depth-three b4096+ub2048 fixtures."""
    if (
        prompt_n not in (4096, 16384, 32768)
        or set(targets) != {"4"}
        or targets["4"] <= 0
    ):
        raise ValueError("Unexpected Qwen4 workload")
    # The last two large microbatches have 2044 and 2048 queries, then
    # four more tokens finish the prompt. There are ten attention layers.
    # The server replays each large prompt batch through the draft layer.
    layers = 11 if server and draft_attention else 10
    expected = Counter()
    for end in range(2048, prompt_n + 1, 2048):
        q = 2044 if end == prompt_n - 2048 else 2048
        expected[f"MP_PROMPT_HEADS {q} {end} 16 2 2051 1"] = layers
    # Only the target-only audit selects one row before the last prompt
    # layer. The server retains all four rows for the draft model.
    if fused:
        prompt_calls = 40 if server else 39
        expected["MP_SHORT_GLU 2048 512 8 4"] = prompt_calls + 40 * targets["4"]
    found = Counter(
        line
        for line in log.splitlines()
        if "MP_SHORT_GLU" in line or "MP_PROMPT_HEADS" in line
    )
    if found != expected:
        raise ValueError(
            f"Unexpected attention or gate coverage. Missing {expected - found}, extra {found - expected}"
        )
    return dict(
        attention_calls=layers * (prompt_n // 2048),
        fused_calls=found["MP_SHORT_GLU 2048 512 8 4"],
    )


def block_coverage(
    log, prompt_n, targets, *, fused, server, dense_enabled=None, replay="off"
):
    """Check the expert and Q5 schedules independently, including replay omissions."""
    from .build_block_selected import PITCH
    from .build_replay_prune import STAGES

    if replay not in ("off", *STAGES) or (not server and replay != "off"):
        raise ValueError("Invalid replay stage")
    stats = coverage(
        log,
        prompt_n,
        targets,
        fused=fused and not server,
        server=server,
        draft_attention=replay in ("off", "ffn"),
    )
    if server:
        # A new command encoder can start between the gate and down nodes.
        # The diagnostic gate count is exact only in the separate audit.
        del stats["fused_calls"]
    if dense_enabled is None:
        dense_enabled = fused
    pitch = PITCH if dense_enabled else 64
    expected = Counter()
    for width, n in ((2044, 1), (2048, prompt_n // 2048 - 1)):
        expected[f"MP_DENSE_STEP 2048 12288 {width} {pitch * 64 * 2}"] = 30 * n
        # The draft layer replays the prompt in the server only. One
        # projection packs four times as many columns as the batch width.
        if server:
            projections = [
                (2048, 512, width, 4),
                (2048, 8192, width, 1),
                (4096, 2048, width, 1),
                (4096, 2048, 4 * width, 1),
                (512, 2048, width, 1),
                (8192, 260, width, 2),
            ]
            if replay != "off":
                projections = [
                    (2048, 512, width, 2),
                    (4096, 2048, 4 * width, 1),
                    (8192, 260, width, 1),
                ]
                if replay in ("ffn", "attention"):
                    projections.append((2048, 8192, width, 1))
            for k, m, cols, repeats in projections:
                expected[f"MP_DENSE_STEP {k} {m} {cols} {pitch * 64 * 2}"] = n * repeats
    dense = Counter(line for line in log.splitlines() if "MP_DENSE_STEP" in line)
    if dense != expected:
        raise ValueError(f"Different Q5 coverage {dense}, expected {expected}")
    down = Counter(line for line in log.splitlines() if "MP_DOWN_STEP" in line)
    count = (40 if server else 39) + 40 * targets["4"]
    rows = 8 if fused else 4
    key = f"MP_DOWN_STEP 512 2048 {rows} "
    if (
        sum(down.values()) != count
        or set(down) - {key + "0", key + "1"}
        or bool(down[key + "1"]) != fused
    ):
        raise ValueError(f"Unexpected down projection trace {down}")
    stats.update(
        q5_calls=sum(dense.values()),
        q5_scratch_bytes=pitch * 64 * 2,
        down_calls=count,
        down_rows_per_simd=rows,
        down_after_gate_same_encoder=down[key + "1"],
    )
    return stats


def audit(oracle, states, lib, fixture, trial, log, *, block=False):
    trace = log.read_text()
    row = check(fixture, oracle, json.loads(trial.read_text()), trace, lib)
    if not row["all_logits_bitwise"] or row["diagnostic"]["first_mismatch_1based"]:
        raise ValueError("Changed scores or tokens")
    compare_states(row, states)
    direct = next(
        x for x in oracle["checks"] if x["input_sha256"] == row["input_sha256"]
    )
    for key in ("tokens_sha256", "output_sha256", "direct_metal_sha256"):
        row[key] = direct[key]
    dispatch = block_coverage if block else coverage
    row.update(
        dispatch(trace, row["prompt_n"], row["target_calls"], fused=True, server=False)
    )
    return row


def validate_screen(data, suite, hashes):
    count = {"short-swiglu": 17, "attention": 24, "ordered-block": 12, "dense": 14}[
        suite
    ]
    rounds = data["rounds"]
    if (
        data["suite"] != suite
        or data["metal_sha256"] != dict(zip(("eight", "selected"), hashes))
        or data["failures"]
        or rounds < 2
        or rounds % 2
        or len(data["outputs"]) != count
        or any(
            len(data["samples_ms"][mode]) != rounds
            or any(set(row) != set(data["outputs"]) for row in data["samples_ms"][mode])
            for mode in ("eight", "selected")
        )
    ):
        raise ValueError("Missing, failed or inconsistent combined kernel screen")


def summarize(root, checks, pairs, first, second, *, block=False):
    hashes = [
        backend.sha(root / name / "libggml-metal.1.dylib")
        for name in ("eight", "selected")
    ]
    validate_screen(first, "ordered-block" if block else "short-swiglu", hashes)
    validate_screen(second, "dense" if block else "attention", hashes)
    dispatch = block_coverage if block else coverage
    audited = {c["input_sha256"]: c for c in checks}
    if (
        len(checks) != 2
        or len(audited) != 2
        or {c["prompt_n"] for c in checks} != {16384, 32768}
    ):
        raise ValueError("Require both long prompt audits")
    if any(
        c["metal_sha256"] != hashes[1] or c["model_sha256"] != checks[0]["model_sha256"]
        for c in checks
    ):
        raise ValueError("Inconsistent score audit builds or weights")
    results = []
    seen = set()
    for a, b in pairs:
        r = pair(a, b, *hashes)
        candidate = r["candidate"]
        key = candidate["input_sha256"]
        if key in seen or candidate["model_sha256"] != checks[0]["model_sha256"]:
            raise ValueError("Repeated input or different weights")
        seen.add(key)
        n = candidate["sample"]["prompt_n"]
        if (
            candidate["profile"] != "b4096+ub2048+mtp3"
            or candidate["draft_rows_requested"] != 65536
            or candidate["draft_start"] != 0
        ):
            raise ValueError("Different draft settings")
        for path, name in ((a, "control"), (b, "candidate")):
            log = path.with_suffix(".server.log").read_text().split("new prompt,")[1]
            r[name].update(
                dispatch(log, n, r["targets"], fused=name == "candidate", server=True)
            )
        r["full_score_audit"] = key in audited
        if key in audited and (
            n != audited[key]["prompt_n"]
            or candidate["sample"]["predicted_n"] != 1024
            or candidate["direct_metal_sha256"] != audited[key]["direct_metal_sha256"]
            or any(
                candidate["sample"][k] != audited[key][k]
                for k in ("tokens_sha256", "output_sha256")
            )
        ):
            raise ValueError("Score audit workload mismatch")
        results.append(r)
    if not audited.keys() <= seen:
        raise ValueError("Missing matching server pair")
    return dict(
        protocol="One fresh pair per input. Same model, runtime, depth and draft rows. Wall time excludes loading.",
        checks=checks,
        pairs=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("oracle", "states", "root", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--block",
        action="store_true",
        help="Audit the paired down projection and Q5 layout",
    )
    parser.add_argument(
        "--screens", type=Path, nargs=2, required=True, metavar=("EXPERT", "PROMPT")
    )
    parser.add_argument("--case", type=Path, action="append", nargs=3, required=True)
    parser.add_argument("--pair", type=Path, action="append", nargs=2, required=True)
    args = parser.parse_args()
    oracle = json.loads(args.oracle.read_text())
    states = json.loads(args.states.read_text())
    checks = [
        audit(oracle, states, args.root / "selected", *case, block=args.block)
        for case in args.case
    ]
    report = summarize(
        args.root,
        checks,
        args.pair,
        *(json.loads(p.read_text()) for p in args.screens),
        block=args.block,
    )
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
