"""Audit the attention and fixed-width cache summaries without model downloads."""

from collections import Counter, defaultdict
import json
from .verify_prefix import ROOT, MODELS, BUILDS

STREAMING = {
    "extended": (14602000, 8192),
    "dense": (16740100, 8192),
    "activations": (16800300, 8192),
    "large": (16938000, 8192),
}
GAUSSIAN = {
    "regular": (28601000, 1024),
    "large": (28702000, 512),
    "decode": (28803000, 512),
}
MISSES = [28601129, 28601501, 28601761, 28601961]


def gradients(records, panel):
    spec = STREAMING if panel == "streaming" else GAUSSIAN
    seen = set()
    total = failed = 0
    for row in records:
        phase = row["phase"]
        meta = row["metadata"]
        key = meta["software"]["torch"], phase
        assert key not in seen
        seen.add(key)
        assert meta["implicit_fallback"] is False
        assert meta["precise_scores"] and meta["peak"] and meta["second"]
        assert meta.get("gaussian", False) is (spec == GAUSSIAN)
        assert meta.get("precise_gaussian", False) is (panel == "gaussian-double")
        if panel == "streaming":
            assert meta["precise_trig"]
            assert meta["extended"] is (phase in ("large", "extended"))
            assert meta["activations"] is (phase == "activations")
            assert row["longest"] == (4099 if phase == "large" else 32767)
        assert meta["large"] is (phase == "large")
        assert meta["decode"] is (
            phase == "decode" or (spec == STREAMING and phase != "large")
        )
        assert (meta["seed"], meta["samples"]) == spec[phase]
        assert (
            sum(row["types"].values()) == sum(row["modes"].values()) == meta["samples"]
        )
        assert len(row["failures"]) == meta["failed"]
        if panel == "gaussian" and phase == "regular":
            assert [r["seed"] for r in row["failures"]] == MISSES
            assert all(r["config"]["mode"] == "erf" for r in row["failures"])
            probes = row["peak_diagnostic"]
            assert [r["seed"] for r in probes] == MISSES
            assert sum(r["changed_rows"] for r in probes) == 7
            assert max(r["largest_change"] for r in probes) == 2**-24
        else:
            assert not row["failures"]
        total += meta["samples"]
        failed += meta["failed"]
    assert seen == {(build, phase) for build in BUILDS for phase in spec}
    return dict(total=total, passed=total - failed, failed=failed)


def fixed(records):
    seen = set()
    totals = defaultdict(Counter)
    phases = {"auto", "forced", "experimental split", "experimental compensated"}
    for report in records:
        phase = report["phase"]
        for row in report["models"]:
            name = row["name"]
            key = report["software"]["torch"], phase, name
            assert key not in seen
            seen.add(key)
            assert report["panel"] == ("reserve" if name == "neo" else "primary")
            assert row["replays"] == row["matches"] == 8 * 257 and row["rejected"] == 3
            assert row["limit"] == 5e-5
            assert row["logits"] >= 0 and row["cache"] >= 0
            assert row["passed"] == (max(row["logits"], row["cache"]) < row["limit"])
            if phase == "auto":
                assert row["native_sdpa_sites"] > 0
                assert row["logits"] == row["cache"] == 0
                assert row["exact"] == row["matches"]
            totals[phase].update(
                matches=row["matches"], exact=row["exact"], passed=int(row["passed"])
            )
    assert seen == {
        (v, p, n) for v in BUILDS for p in phases for n in MODELS - {"bloomz"}
    }
    return dict(totals)


def audit(root=ROOT):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    results = {}
    for panel in ("streaming", "gaussian", "gaussian-double", "decode"):
        rows = json.loads((root / (panel + ".json")).read_bytes())
        results[panel] = fixed(rows) if panel == "decode" else gradients(rows, panel)
    return results


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
