"""Cross-check the saved solver ledger against the two M5 runs, offline.

This checks provenance, disjointness and counts. Re-run both solvers with
the original images and Z3 to recheck the actual implications.
"""

import json
import re
from pathlib import Path

from .verify_close6 import load
from .verify_return_panel import ROOT, audit


def verify_division(row, local, root=ROOT):
    report = json.loads((root / "division.json").read_bytes())
    for k in ("sha256", "ir_sha256"):
        assert report[k] == row[k]
    assert report["z3"] == "4.14.1"
    assert len(report["excluded"]) == 10
    assert {("primary", 78, c) for c in report["excluded"]} == local
    assert report["rejected_mutations"] == [
        "reciprocal bias",
        "correction",
        "tail coefficient",
        "final high word",
    ]
    results = report["reciprocals"]
    assert (results["limit"], results["word"], results["bias"]) == (
        1 << 26,
        1 << 32,
        (32 << 23) - 2,
    )
    assert len(results["max_deficits"]) == 3 and all(
        0 < v <= 2**27 for v in results["max_deficits"]
    )
    assert len(set(results["sha256"])) == 3 and all(
        re.fullmatch("[0-9a-f]{64}", h) for h in results["sha256"]
    )
    probes = []
    for version in ("2.9.1", "2.14.0"):
        data = json.loads((root / f"reciprocal-{version}.json").read_bytes())
        probe = data.pop("probe")
        assert data == results and probe.pop("torch") == version
        assert probe["implicit_fallback"] is False
        assert probe["ulp_counts"] == [0, 2**26, 0]
        assert all(
            re.fullmatch("[0-9a-f]{64}", probe[k]) for k in ("source_sha256", "sha256")
        )
        probes.append(probe)
    assert probes[0] == probes[1]
    for version in ("2.9.1", "2.14.0"):
        tests = json.loads((root / f"rounding-{version}.json").read_bytes())
        assert tests["torch"] == version and tests["implicit_fallback"] is False
        assert tests["sha256"] == row["sha256"] and tests["monitor"] == "%tid.x"
        assert (
            tests["seed"] == 7841
            and tests["errors"] == [0, 0]
            and tests["hit"] == [False, False]
        )
        assert sorted(tests["guards"]) == sorted(row["excluded"] + report["excluded"])
        for launch, (b, s, n, d, grid) in zip(
            tests["launches"],
            [(2, 8193, 17, 121, 16381), (1, 131073, 2, 129, 16384)],
            strict=True,
        ):
            assert launch["args"][3:] == [s, n, d, b * s * n * d]
            assert launch["args"][0]["shape"] == [b, s, n, d]
            assert launch["args"][1]["shape"] == [b, n, s, d]
            assert launch["block"] == [64] and 64 <= min(tests["guards"])
            assert launch["grid"] == [grid]


def verify(path: Path = ROOT / "bounds.json"):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    hits, unseen = audit("2.14.0")
    assert (hits, unseen) == audit("2.9.1")
    panels = [
        {
            (r["panel"], r["id"]): r
            for r in json.loads((ROOT / f"panel-{v}.json").read_bytes())["rows"]
        }
        for v in ("2.9.1", "2.14.0")
    ]
    data = json.loads(path.read_bytes())
    assert data["z3"] == "4.14.1" and data["limit"] == 1 << 26
    assert len(data["rows"]) == len(panels[0]) == 34
    symbolic, local, controls, checked = set(), set(), set(), set()
    loops = 0
    for r in data["rows"]:
        key = r["panel"], r["id"]
        assert key not in checked
        checked.add(key)
        a, b = (panel[key] for panel in panels)
        assert a["sha256"] == b["sha256"] == r["sha256"]
        assert a["launches"] == b["launches"]
        assert re.fullmatch("[0-9a-f]{64}", r["ir_sha256"])
        assert len(set(r["headers"])) == len(r["headers"])
        loops += len(r["headers"])
        pcs = {s["continuation"] for s in b["guards"]}
        assert len(set(r["excluded"])) == len(r["excluded"])
        assert set(r["excluded"]) <= pcs
        symbolic.update((*key, c) for c in r["excluded"])
        controls.update((*key, c) for c in r["reachable_controls"])
        if key == ("primary", 78):
            transpose = r
            extra = []
            for version in ("2.9.1", "2.14.0"):
                test = json.loads((ROOT / f"transpose-{version}.json").read_bytes())
                assert test["torch"] == version and test["implicit_fallback"] is False
                assert test["seed"] == 7841 and test["sha256"] == r["sha256"]
                assert set(test["guards"]) == pcs and test["errors"] == [0] * 5
                assert test["hit"] == [False] * 5 and len(test["launches"]) == 5
                extra.append(test["launches"])
            assert extra[0] == extra[1]
            assert len(r["fixed"]) == 9 and len(pcs) == 16
            assert {t["args"][3] for t in extra[0]} == {17, 63, 127, 512, 1024}
            for t, record in zip(b["launches"] + extra[0], r["fixed"], strict=True):
                assert (
                    t["block"] == [64]
                    and len(t["grid"]) == 1
                    and 0 < t["grid"][0] <= min(pcs)
                )
                assert record["shape"] == [*t["args"][3:7], t["grid"][0] * 64]
                assert set(record["excluded"]) == pcs and len(record["excluded"]) == 16
            local.update((*key, c) for c in pcs - set(r["excluded"]))
        else:
            assert not r["fixed"] and set(r["excluded"]) == pcs
        if key == ("primary", 169):
            assert r["rejected_mutations"] == ["mov.u32 %r9, 0;", "mov.u32 %r9, %r469;"]
        else:
            assert not r["rejected_mutations"]
    assert symbolic.isdisjoint(local) and symbolic | local == set(unseen)
    assert (len(symbolic), len(local), loops) == (101, 10, 18)
    group = {
        (g["panel"], g["id"], g["continuation"])
        for g in load("guards")
        if g["guard"] == "nonzero/or.b32"
    }
    assert controls == group & hits and len(controls) == 8
    assert (len(group & symbolic), len(group & local)) == (72, 10)
    verify_division(transpose, local)
    print(
        f"148 input-covered, 111 diagnostic-only with conditional bounds. {loops} loop headers, 8 reachable controls, 6 rejected mutations. 67,108,864 divisors per build."
    )


if __name__ == "__main__":
    verify()
