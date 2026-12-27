"""Estimate the request share exposed to a change from split and unsplit runs.

Run with the folder containing the M5 Max measurement JSON. Timings from the
split graphs are used only for fractions. Measured changes come from pairs.
"""

import json
from math import isfinite
from pathlib import Path
from statistics import median

from .compare_joint import check_pair


def saved_fraction(share, speedup):
    if not 0 <= share <= 1 or not isfinite(speedup) or speedup <= 0:
        raise ValueError("Invalid time fraction or speedup")
    return share * (1 - 1 / speedup)


def compare_mlx(rows, skew):
    """Separate the effects of route grouping and pairing for identical inputs."""
    selected = [
        row for row in rows
        if row["n"] == 2048 and row["skew"] == skew and row["mode"] in ("ordered", "pair")
    ]
    by_mode = {r["mode"]: r for r in selected}
    if len(selected) != 2 or set(by_mode) != {"ordered", "pair"}:
        raise ValueError("Need one grouped and one paired measurement")
    grouped, paired = by_mode["ordered"], by_mode["pair"]
    if not all(row["exact"] for row in selected) or any(
        not paired[key] or paired[key] != grouped[key] for key in ("routes", "output")
    ):
        raise ValueError("Mismatched routes or output")
    for row in selected:
        if any(not isfinite(row[k]) or row[k] <= 0 for k in ("control_ms", "reuse_ms")):
            raise ValueError("Invalid timing")
    return {
        "grouped_over_unordered": grouped["control_ms"] / grouped["reuse_ms"],
        "paired_over_unordered": paired["control_ms"] / paired["reuse_ms"],
        "paired_over_grouped": grouped["reuse_ms"] / paired["reuse_ms"],
    }


def estimate(trace, controls):
    if len(controls) != 5:
        raise ValueError("Need five unsplit controls")
    for control in controls:
        check_pair(trace["audit"], control)
        stats = control["stats"]
        if stats["predicted_n"] != 1024 or stats["prompt_n"] != stats["fresh_n"]:
            raise ValueError("Incomplete fresh request")
        if not 0 < stats["target_ms"] < stats["decode_ms"] <= stats["wall_ms"]:
            raise ValueError("Verification must be part of generation")
        if not 0 < stats["prompt_ms"] <= stats["wall_ms"] - stats["decode_ms"]:
            raise ValueError("Overlapping request times")
    result = {}
    for phase, clock in (("prompt/2048", "prompt_ms"), ("verification/4", "target_ms")):
        sample = trace["phases"][phase]
        fraction = median(c["stats"][clock] / c["stats"]["wall_ms"] for c in controls)
        out = {"phase": fraction}
        for name in ("dense", "experts", "attention"):
            out[name] = fraction * sample["components_ms"][name] / sample["mean_ms"]
        for shape in ("q5_K:2048x12288", "q6_K:256x8192"):
            out[shape] = fraction * sample["operations_ms"]["projection " + shape] / sample["mean_ms"]
        if not all(0 <= t <= fraction for t in out.values()):
            raise ValueError("Invalid profile fraction")
        result[phase] = out
    return result


def analyze(folder):
    def load(name):
        return json.loads((folder / (name + ".json")).read_text())

    schedules = [load(f"schedule-{layer}") for layer in (0, 38)]
    ratios = {}
    for skew, label in ((False, "uniform"), (True, "skewed")):
        samples = [compare_mlx(data["rows"], skew) for data in schedules]
        ratios[label] = {key: median(r[key] for r in samples) for key in samples[0]}
    requests = {}
    rows = load("public-base")
    for n in (16, 32):
        controls = [r["lab"] for r in rows if r["n"] == n]
        trace = load(f"trace{n}")
        if any(r["model"] != trace["model_sha256"] for r in rows):
            raise ValueError("Model changed between trace and unsplit runs")
        if {r["round"] for r in rows if r["n"] == n} != set(range(5)):
            raise ValueError("Expected five different rounds")
        fractions = estimate(trace, controls)
        prompt_experts = fractions["prompt/2048"]["experts"]
        q5 = sum(d["q5_K:2048x12288"] for d in fractions.values())
        requests[f"{n}K"] = {
            "estimated_request_fractions": fractions,
            "hypothetical_prompt_expert_savings": {
                label: saved_fraction(prompt_experts, ratio["paired_over_grouped"])
                for label, ratio in ratios.items()
            },
            "q5_cost_reduction_needed_for_3pct": 0.03 / q5,
        }
    return {"mlx_ratios_of_medians": ratios, "gguf_estimates": requests}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(analyze(parser.parse_args().folder), indent=2, allow_nan=False))
