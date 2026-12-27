"""Evaluate saved 16K/32K MetalPort trials without loading a model or changing defaults."""

import json
import math
from pathlib import Path
import re

from metalport.gguf.engine import LIBS, WORKER
from metalport.gguf.engine_benchmark import summarize
from .compare_joint import DIGESTS, METAL, WORK, check_pair

GOLD = Path(__file__).resolve().parents[2] / "evidence/qwen4/verification-logits.json"
SIDES = ["direct", "candidate"]
LENGTHS = (16384, 32768)


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _sha(value):
    _require(
        isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "Invalid digest"
    )


def _time(value):
    _require(
        type(value) in (int, float) and math.isfinite(value) and value > 0,
        "Invalid elapsed time",
    )
    return {"request_ms": value}


def _work(stats):
    for key in (
        "prompt_n",
        "predicted_n",
        "draft_n",
        "accepted_n",
        "cache_n",
        "rejections",
        "depth",
    ):
        _require(type(stats[key]) is int and stats[key] >= 0, f"Invalid {key}")
    _require(0 < stats["depth"] <= 7, "Invalid proposal depth")
    widths = stats["widths"]
    _require(
        all(
            k in {str(i) for i in range(1, stats["depth"] + 2)}
            and type(v) is int
            and v > 0
            for k, v in widths.items()
        ),
        "Invalid verification widths",
    )
    _require(
        stats["cache_n"] == 0
        and stats["fresh_n"] == stats["prompt_n"] > 0
        and stats["draft_n"] > 0
        and stats["fallback"] == ""
        and sum((int(k) - 1) * v for k, v in widths.items()) == stats["draft_n"]
        and sum(widths.values()) + stats["accepted_n"] == stats["predicted_n"] - 1
        and stats["accepted_n"] + stats["rejections"] <= stats["draft_n"],
        "Cached, inactive or inconsistent verification",
    )
    return [stats[k] for k in (*WORK, "depth")]


def _measurements(pairs, workloads):
    gold = {row["prompt_n"]: row for row in json.loads(GOLD.read_text())["checks"]}
    groups = {n: {} for n in LENGTHS}
    builds = {}
    modes = {}
    config = None
    for pair in pairs:
        direct, candidate = pair["direct"], pair["candidate"]
        check_pair(direct, candidate)
        n = direct["stats"]["prompt_n"]
        _require(n in groups, "Unexpected prompt length")
        i = pair["round"]
        _require(
            type(i) is int and i >= 0 and i not in groups[n],
            "Duplicate or invalid round",
        )
        _require(pair["order"] in (SIDES, SIDES[::-1]), "Invalid run order")
        groups[n][i] = pair
        for side in SIDES:
            row = pair[side]
            stats = row["stats"]
            _work(stats)
            _require(
                stats["predicted_n"] == 1024
                and stats["prompt_ends"] == gold[n]["prompt_ends"]
                and row["gpu_selection"] is False,
                "Incomplete or unaudited fixture",
            )
            for field in DIGESTS:
                expected = (
                    gold[n]["checks"]["direct"]["logits_sha256"]
                    if field == "scores_sha256"
                    else gold[n][field]
                )
                _require(row[field] == expected, f"Reference mismatch for {field}")
            caps = row["capabilities"]
            settings = (
                {k: v for k, v in caps.items() if k != "load_ms"},
                stats["depth"],
                stats["predictor"],
            )
            if config is None:
                config = settings
            _require(
                config == settings
                and caps["architecture"]
                and caps["plugin"]
                and 0 < stats["depth"] <= caps["max_depth"] <= 7,
                "Changed engine configuration",
            )
            manifest = row["manifest"]
            _require(set(manifest) == {*LIBS, WORKER}, "Incomplete artifact manifest")
            for digest in manifest.values():
                _sha(digest)
            _require(
                builds.setdefault(side, manifest) == manifest
                and modes.setdefault(side, row["mode"]) == row["mode"],
                "Changed build across trials",
            )
    if builds:
        changed = {
            k for k in builds["direct"] if builds["direct"][k] != builds["candidate"][k]
        }
        _require(
            changed in ({METAL}, {WORKER}),
            "Expected a single changed Metal library or worker",
        )
    for n, rounds in groups.items():
        if not rounds:
            continue
        _require(set(rounds) == set(range(len(rounds))), "Missing round in sequence")
        samples = []
        for i in range(len(rounds)):
            pair = rounds[i]
            if i:
                _require(
                    pair["order"] == rounds[i - 1]["order"][::-1],
                    "Run order did not alternate",
                )
                check_pair(rounds[0]["direct"], pair["direct"])
            samples.append(
                {side: _time(pair[side]["stats"]["wall_ms"]) for side in SIDES}
            )
        summary = summarize(samples)
        _require(
            all(math.isfinite(v) for v in summary.values()), "Invalid timing summary"
        )
        workloads[f"{n // 1024}K"] = dict(pairs=len(samples), **summary)
    return builds


def _independent(reports, builds):
    seen = set()
    complete = True
    _require(isinstance(reports, list), "Expected a list of transfer reports")
    for report in reports:
        _require(
            report["builds"]
            == dict(control=builds["direct"], candidate=builds["candidate"]),
            "Transfer build mismatch",
        )
        model = report["model_sha256"]
        _require(
            isinstance(model, list) and model and not seen.intersection(model),
            "Repeated model",
        )
        for shard in model:
            _sha(shard)
        seen.update(model)
        cases = report["cases"]
        complete &= {"copy", "code"}.issubset(cases)
        prompts = set()
        for name, case in cases.items():
            for field in (
                "input_sha256",
                "output_sha256",
                "text_sha256",
                "scores_sha256",
            ):
                _sha(case[field])
            _require(case["input_sha256"] not in prompts, "Repeated transfer prompt")
            prompts.add(case["input_sha256"])
            samples = []
            work = None
            for pair in case["pairs"]:
                for side in ("control", "candidate"):
                    stats = pair[side]
                    current = _work(stats)
                    if work is None:
                        work = current
                    _require(
                        current == work and stats["predictor"] == "lookup",
                        "Changed transfer work",
                    )
                samples.append(
                    dict(
                        direct=_time(pair["control"]["request_ms"]),
                        candidate=_time(pair["candidate"]["request_ms"]),
                    )
                )
            if len(samples) < 5:
                complete = False
            else:
                _require(
                    summarize(samples)["median_savings_pct"] >= 0,
                    f"Independent regression on {name}",
                )
    return len(reports) >= 2 and complete


def _rollback(report, candidate):
    _require(report["manifest"] == candidate, "Rollback build mismatch")
    for field in ("input_sha256", "output_sha256", "direct_scores_sha256"):
        _sha(report[field])
    _require(
        report["tokens"] >= 10 and report["capabilities"]["max_depth"] == 7,
        "Incomplete rollback probe",
    )
    seen = set()
    for row in report["synthetic"]:
        pos = row["reject_at"]
        if pos == 0:
            _require(
                row["scores_sha256"] in (None, report["direct_scores_sha256"])
                and row["stats"]["rejections"] == 0,
                "Rollback control drift",
            )
            continue
        stats = row["stats"]
        _require(
            type(pos) is int
            and 1 <= pos <= 7
            and pos not in seen
            and row["width"] == 8
            and stats["rejections"] == 1
            and stats["widths"]["8"] > 0
            and stats["cache_n"] == 0
            and stats["predicted_n"] == report["tokens"]
            and row["scores_sha256"] == report["direct_scores_sha256"],
            "Invalid forced rejection",
        )
        seen.add(pos)
    return len(seen) == 7


def assess(pairs, transfer=None, rollback=None):
    """Return an evidence decision for a fixed-work experiment.

    Provide zero-based rounds with explicit order, direct and candidate rows from
    engine_fixture.measure augmented with mode and manifest. Transfer is a list
    of compare_verifiers.measure reports. Rollback is engine_ceiling.probe output
    augmented with the tested candidate's manifest. Both probes validate output
    tokens and text before returning their audit records.
    """
    workloads = {}

    def result(decision, reason):
        return dict(decision=decision, reason=reason, workloads=workloads)

    try:
        _require(isinstance(pairs, list), "Expected a list of pairs")
        builds = _measurements(pairs, workloads)
        for name, summary in workloads.items():
            if summary["pairs"] >= 5 and not summary["clears_timing_gate"]:
                return result(
                    "reject", f"{name} missed the wall-time or variability threshold"
                )
        if len(workloads) < 2 or any(v["pairs"] < 5 for v in workloads.values()):
            return result(
                "incomplete", "Need five alternating pairs at both 16K and 32K"
            )
        transfer_ok = transfer is not None and _independent(transfer, builds)
        rollback_ok = rollback is not None and _rollback(rollback, builds["candidate"])
        if not transfer_ok:
            return result(
                "incomplete",
                "Need two independent models with five copy and code pairs each",
            )
        if not rollback_ok:
            return result(
                "incomplete", "Need forced rejections at positions 1 through 7"
            )
        return result(
            "eligible", "Matched work, timing, transfer and rollback checks passed"
        )
    except (
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
        OverflowError,
        OSError,
    ) as exc:
        return result("reject", f"Invalid evidence ({exc})")
