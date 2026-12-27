"""Screen experimental changes cheaply. Only improvement_gate can qualify a build."""

from math import isfinite
from statistics import median


def screen_action(short, long, *, incremental=True):
    """Use paired percent savings for triage only. Never promote on screen data."""
    if len(short) != len(long) or len(short) not in (1, 2):
        raise ValueError("Expected one or two complete 16K/32K rounds")
    if any(not isfinite(x) for sample in (short, long) for x in sample):
        raise ValueError("Nonfinite savings")
    low, high = sorted((median(short), median(long)))
    if incremental:
        # The measured incumbent is within 0.4 percentage points of the gate.
        # Allow small promising effects to earn an order-reversed second look.
        if low >= 0.35:
            return "full"
        if low < -0.40 or (low + high) / 2 < 0.12:
            return "defer"
        if len(short) == 1:
            return "reverse"
        return "full" if low >= 0.20 else "defer"
    # Standalone candidates compete against the original control. A useful
    # isolated signal can be tested on the combined path in a later experiment.
    if low >= 2.5:
        return "full"
    if len(short) == 1 and low > 0.2 and high >= 1.0:
        return "reverse"
    return "full" if low >= 1.5 else "defer"


def exposure(trace, stats, key, *, exclude=None):
    """Estimate milliseconds at stake using unsplit phase times and split shares."""
    total = 0.0
    for phase, clock in (("prompt/2048", "prompt_ms"), ("verification/4", "target_ms")):
        if clock == exclude:
            continue
        part = trace["phases"][phase]
        if key == "submission":
            share = part["operations_ms"].get("EMPTY", 0.0)
        elif key.startswith("projection "):
            share = sum(v for k, v in part["operations_ms"].items() if k.startswith(key))
        else:
            share = part["components_ms"].get(key, 0.0)
        if not 0 <= share <= part["mean_ms"] or not 0 < stats[clock] <= stats["wall_ms"]:
            raise ValueError("Invalid profile")
        total += stats[clock] * share / part["mean_ms"]
    return total
