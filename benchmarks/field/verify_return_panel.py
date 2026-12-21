"""Verify the U17.2 follow-up against the previous 125-site residual set."""

import json
from collections import Counter
from pathlib import Path

from .verify_close6 import load, returns

ROOT = Path(__file__).resolve().parents[2] / "evidence/field/u172"


def audit(version):
    data = json.loads((ROOT / f"{version}.json").read_bytes())
    extra = json.loads((ROOT / f"panel-{version}.json").read_bytes())
    for record in (data, extra):
        assert record["torch"] == version and record["implicit_fallback"] is False
    assert extra["seed"] == 377161
    previous = {
        (r["panel"], r["id"]): r["sha256"]
        for r in load("../local30/214-returns")["rows"]
    }
    baseline = returns("214")[1]
    kinds = {
        (s["panel"], s["id"], s["continuation"]): s["guard"] for s in load("guards")
    }
    assert set(kinds) == baseline and len(baseline) == 125
    hits = set()
    checks = guards = 0
    for row in data["rows"]:
        p, i = row["panel"], row["id"]
        assert previous[p, i] == row["sha256"]
        n = len(row["errors"])
        assert row["errors"] == [0] * n and n > 0
        assert len(row["native"]["runs"]) == n
        for trial in row["native"]["runs"]:
            assert trial["max_abs"] == 0 and trial["launches"] == 1
            guards += trial["guards"]
        checks += n
        for site in row["probes"]:
            key = p, i, site["continuation"]
            assert key in baseline and len(site["taken"]) == n
            if any(site["taken"]):
                hits.add(key)
    assert (checks, guards, len(hits)) == (20, 28, 14)
    assert Counter(kinds[k] for k in hits) == {
        "nonzero/or.b32": 8,
        "nonzero/cvt.u32.u64": 1,
        "or.pred": 3,
        "setp.gt.u32": 2,
    }
    unseen = {}
    assert len(extra["rows"]) == 34
    assert sum(len(r["errors"]) for r in extra["rows"]) == 140
    for row in extra["rows"]:
        p, i = row["panel"], row["id"]
        assert previous[p, i] == row["sha256"]
        n = len(row["launches"])
        assert (
            len(row["errors"]) == n
            and n >= 4
            and all(0 <= x < 2e-6 for x in row["errors"])
        )
        assert row["hit"] == [False] * n
        for site in row["guards"]:
            key = p, i, site["continuation"]
            assert key not in unseen
            assert all(t["grid"][0] <= key[2] for t in row["launches"])
            unseen[key] = site["reads"]
    assert set(unseen) == baseline - hits
    assert sum("memory" not in v for v in unseen.values()) == 90
    return hits, unseen


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    first = audit("2.9.1")
    assert first == audit("2.14.0")
    print(
        "148/259 input-covered, 111 diagnostic-only, 14 new hits including 8 OR guards"
    )


if __name__ == "__main__":
    main()
