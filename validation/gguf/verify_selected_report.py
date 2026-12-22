"""Validate the Q6 verifier trace and every retained score against packed direct."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from metalport.gguf import backend
from .verify_blocks import validate_control
from .verify_state import diagnostic
from .verification_fixture import prompt_batches


def target_count(log, expected):
    counts = Counter()
    for line in log.splitlines():
        if "MP_Q6_TARGET" not in line:
            continue
        match = re.fullmatch(r"MP_Q6_TARGET (\d+) (\d+) (\d+) (\d+)", line)
        if not match:
            raise ValueError("Malformed target trace")
        k, vocab, width, limit = map(int, match.groups())
        if k != 2048 or vocab != 248320 or width not in (4, 8) or limit:
            raise ValueError("Unexpected or masked target")
        counts[str(width)] += 1
    if not counts or dict(counts) != expected:
        raise ValueError("Missing or duplicate Q6 projections")
    return dict(counts)


def server_count(row, log):
    if log.count("new prompt,") != 1:
        raise ValueError("Require one fresh request")
    return target_count(
        log.split("new prompt,")[1],
        {k: v for k, v in row["graph_widths"].items() if k in ("4", "8")},
    )


def check(fixture, reference, trial, log, metal):
    control = validate_control(fixture)
    n = control["sample"]["prompt_n"]
    oracle = next(x for x in reference["checks"] if x["prompt_n"] == n)
    if (
        control["model_sha256"] != reference["model_sha256"]
        or control["server_sha256"] != reference["server_sha256"]
        or control["metal_sha256"] != oracle["direct_metal_sha256"]
        or prompt_batches((fixture / "server.log").read_text(), n)
        != oracle["prompt_ends"]
        or list(map(int, (fixture / "ids.txt.ends").read_text().split()))
        != oracle["prompt_ends"]
        or control["input_sha256"] != oracle["input_sha256"]
        or any(
            control["sample"][key] != oracle[key]
            for key in ("tokens_sha256", "output_sha256")
        )
    ):
        raise ValueError("Direct fixture differs from recorded reference")
    direct = oracle["checks"]["direct"]
    if (
        direct["first_mismatch_1based"]
        or direct["width"] != 1
        or direct["vocab"] != 248320
    ):
        raise ValueError("Invalid direct reference")
    count = control["sample"]["predicted_n"]
    width = trial["width"]
    if width not in (4, 8) or count != 1024:
        raise ValueError("Unexpected workload")
    info = diagnostic(
        trial, log, oracle["prompt_ends"], count, trial["audit_token"], width, True
    )
    complete = width - 1 + (count - 1 - width * (width - 1) // 2) // width
    calls = target_count(log, {str(width): complete})
    equal = (
        info["vocab"] == direct["vocab"]
        and info["logits_sha256"] == direct["logits_sha256"]
    )
    return dict(
        input_sha256=oracle["input_sha256"],
        prompt_n=n,
        model_sha256=control["model_sha256"],
        metal_sha256=backend.sha(metal / "libggml-metal.1.dylib"),
        target_calls=calls,
        direct_logits_sha256=direct["logits_sha256"],
        all_logits_bitwise=equal,
        diagnostic=info,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("oracle", type=Path)
    p.add_argument("lib", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--case",
        nargs=3,
        action="append",
        type=Path,
        required=True,
        metavar=("FIXTURE", "ROW", "LOG"),
    )
    a = p.parse_args()
    data = json.loads(a.oracle.read_text())
    checks = [
        check(f, data, json.loads(row.read_text()), log.read_text(), a.lib)
        for f, row, log in a.case
    ]
    with a.out.open("x") as stream:
        json.dump(checks, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if not all(
        r["all_logits_bitwise"] and not r["diagnostic"]["first_mismatch_1based"]
        for r in checks
    ):
        p.error("Rejected changed scores or output IDs")
