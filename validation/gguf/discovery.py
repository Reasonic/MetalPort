"""Triage one structural idea per mechanism. This module cannot qualify a build."""

from math import isfinite
from statistics import median


def priority(exposure_ms, fraction, confidence, cost_minutes):
    """Conservative expected milliseconds saved per minute of proof work."""
    if len(exposure_ms) != 2 or not all(isfinite(x) and x > 0 for x in exposure_ms):
        raise ValueError("Need two positive exposure estimates")
    if not (0 < fraction <= 1 and 0 < confidence <= 1 and
            isfinite(cost_minutes) and cost_minutes > 0):
        raise ValueError("Invalid discovery estimate")
    return min(exposure_ms) * fraction * confidence / cost_minutes


def decide(short, long):
    """Only request fresh qualification after material matched improvements."""
    if len(short) != len(long) or len(short) not in (1, 2):
        raise ValueError("Expected one pair per length, optionally reversed")
    if not all(isfinite(x) and x < 100 for x in [*short, *long]):
        raise ValueError("Invalid wall time savings")
    low, high = sorted([median(short), median(long)])
    if len(short) == 1:
        if low >= 1.0:
            return "full"
        if low >= 0.15 and high >= 0.75:
            return "reverse"
        return "defer"
    # Reversing order must still show a gain at each length.
    return "full" if low >= 0.5 and min(*short, *long) > 0 else "defer"
