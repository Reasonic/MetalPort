"""Measure resident, staged inference cases and compare like-for-like reports."""
from collections.abc import Callable, Mapping
import math
from statistics import median
from time import perf_counter
from .runtime import session, synchronizer


def measure(device, cases: Mapping, variants: Mapping[str, Callable], stages, inspect,
            *, warmups=1, repeats=4):
    """variant(case, mark) must call mark(stage_name) at every stage boundary.

    inspect(case_name, variant_name, output) runs once per case and variant
    outside the timer. It returns the evidence used for quality checks.
    """
    stages = tuple(stages)
    if (not cases or not variants or not stages or len(set(stages)) != len(stages)
            or "total" in stages or repeats < 2 or warmups < 1):
        raise ValueError("Invalid benchmark design")
    sync = synchronizer(device)
    rows = {}
    names = list(variants)
    with session(device) as calls:
        for case_index, (case_name, case) in enumerate(cases.items()):
            rows[case_name] = {k: {"samples": []} for k in names}
            for step in range(-warmups, repeats):
                order = names if (step+case_index)%2 == 0 else reversed(names)
                for key in order:
                    row = rows[case_name][key]
                    marks = []
                    def mark(stage):
                        sync()
                        marks.append((stage, perf_counter()))
                    calls.clear()
                    sync()
                    start = perf_counter()
                    output = variants[key](case, mark)
                    if tuple(k for k, _ in marks) != stages:
                        raise ValueError("Missing, duplicated or out-of-order benchmark stage")
                    if step >= 0:
                        previous = start
                        sample = {}
                        for stage, end in marks:
                            sample[stage] = (end-previous)*1000
                            previous = end
                        sample["total"] = (previous-start)*1000
                        row["samples"].append(sample)
                        if step == 0:
                            row["calls"] = dict(calls)
                            row["quality"] = inspect(case_name, key, output)
                        elif dict(calls) != row["calls"]:
                            raise ValueError("Adapter calls changed between trials")
                        print(case_name, key, step+1, round(sample["total"], 2), "ms", flush=True)
                    del output
    return rows


def summarize(protocol, rows):
    """Always recompute medians from positive, finite per-trial durations in ms."""
    keys = [*protocol["stages"], "total"]
    if set(rows) != set(protocol["inputs"]):
        raise ValueError("Case mismatch")
    summary = {}
    for case, variants in rows.items():
        if set(variants) != set(protocol["modes"]):
            raise ValueError("Mode mismatch")
        summary[case] = {}
        for mode, row in variants.items():
            samples = row["samples"]
            if len(samples) != protocol["repeats"]:
                raise ValueError("Incomplete run")
            for s in samples:
                if (set(s) != set(keys) or any(not math.isfinite(t) or t <= 0 for t in s.values())
                        or not math.isclose(sum(s[k] for k in keys[:-1]), s["total"], rel_tol=1e-7)):
                    raise ValueError("Invalid stage timing")
            summary[case][mode] = {k:median(s[k] for s in samples) for k in keys}
    return summary


def compare(reference, candidate, check):
    """Return per-case and aggregate ratios only after every pair passes validation."""
    protocol = reference["protocol"]
    if candidate["protocol"] != protocol:
        raise ValueError("Benchmark protocols differ")
    left, right = [summarize(protocol, r["rows"]) for r in (reference, candidate)]
    quality = {}
    for case in left:
        quality[case] = {}
        for mode in left[case]:
            quality[case][mode] = check(reference["rows"][case][mode],candidate["rows"][case][mode])
    results = {}
    for mode in protocol["modes"]:
        by_case = {case: {k:left[case][mode][k]/right[case][mode][k]
                          for k in left[case][mode]} for case in left}
        times = [sum(s[c][mode]["total"] for c in s)/len(s) for s in (left,right)]
        results[mode] = dict(reference_ms=times[0],candidate_ms=times[1],
                             candidate_speedup=times[0]/times[1], by_case=by_case)
    return dict(ratios=results,quality=quality)
