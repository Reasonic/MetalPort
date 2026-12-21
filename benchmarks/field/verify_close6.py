"""Recompute reported counts from the checked-in M5 observations, offline."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[2] / "evidence/field/close6"


def load(name):
    return json.loads((ROOT / (name + ".json")).read_bytes())


def returns(tag):
    baseline = load("../local30/" + tag + "-returns")
    old = {(r["panel"], r["id"]): r for r in baseline["rows"]}
    unseen = {
        (p, i, s["continuation"])
        for (p, i), r in old.items()
        for s in r["sites"]
        if not any(s["taken"])
    }
    assert baseline["prior"] == 112 and len(unseen) == 146
    reached = set()
    rows = load("ranges-" + tag)
    assert len({(r["panel"], r["id"]) for r in rows}) == len(rows) == 14
    assert sum(len(r["errors"]) for r in rows) == 48
    for row in rows:
        p, i = row["panel"], row["id"]
        assert row["sha256"] == old[p, i]["sha256"]
        assert row["rejected"] == (
            [[j, "Metal launch rejected: wide arithmetic range"] for j in (1, 2, 3)]
            if i == 105
            else []
        )
        assert all(0 <= v < 1e-6 for v in row["errors"])
        for site in row["probes"]:
            key = (p, i, site["continuation"])
            assert key in unseen and len(site["taken"]) == len(row["errors"])
            if any(site["taken"]):
                reached.add(key)
    assert len(reached) == 21 and len(unseen - reached) == 125
    return reached, unseen - reached


def verify_guards(remaining):
    guards = load("guards")
    assert len(guards) == 125
    assert {(r["panel"], r["id"], r["continuation"]) for r in guards} == remaining
    assert Counter(r["guard"] for r in guards) == {
        "nonzero/or.b32": 90,
        "nonzero/shr.s32": 11,
        "setp.gt.u32": 11,
        "nonzero/add.u32": 6,
        "or.pred": 5,
        "nonzero/cvt.u32.u64": 1,
        "setp.geu.f32": 1,
    }


def overlap():
    stages = load("stages")
    assert [s["stages"] for s in stages] == [2, 3]
    total = 0
    for stage in stages:
        assert [r["slots"] for r in stage["trials"]] == [1, 2, 3, 3, 2, 1]
        for trial in stage["trials"]:
            rows = trial["intervals_ns"]
            assert len(rows) == 10 and trial["tiles"] == 640
            total += trial["tiles"]
            slots = trial["slots"]
            duration = 0
            for i, (a, b, c, d) in enumerate(rows):
                assert 0 < a < b <= c < d < 2**64 - 1
                if i >= slots:
                    assert rows[i - slots][3] <= a
                end = a
                for x, y in sorted(r[2:] for r in rows[:i]):
                    duration += max(0, min(b, y) - max(x, end))
                    end = max(end, y)
            assert duration == trial["overlap_ns"] and (duration > 0) == (slots > 1)
            assert sum(b - a for a, b, _, _ in rows) == trial["copy_ns"]
    assert total == 7680


def generation(manifest):
    seen = set()
    matched = auto = 0
    for x in load("generation"):
        version = x["software"]["torch"]
        assert x["software"]["runtime_sha256"] == manifest["runtime_sha256"]
        assert not x["implicit_fallback"] and x["journal"]
        assert x["dtype"] == "float32" and x["impl"] == "sdpa"
        (row,) = x["rows"]
        assert (
            row["passed"]
            and row["sites"] + row.get("native_sdpa_sites", 0) == 12
            and row["name"] == "neo"
        )
        assert len(row["runs"]) == 8
        steps, cap, key = {
            "2.9.1": (72, 128, "bounded_products"),
            "2.14.0": (24, 256, "direct_metal"),
        }[version]
        assert (x["steps"], x["capacity"]) == (steps, cap)
        if x["auto"]:
            assert (
                x["independent"]
                and row["native_sdpa_sites"] == 12
                and row["calls"] == 0
            )
        else:
            assert row[key] == row["calls"] == 12 * (steps + 1) * 8
        for trial in row["runs"]:
            assert trial["exact"] == steps + 1 and trial["errors"] == [0, 0, 0]
            assert trial["matched"] == trial["total"] == trial["batch"] * (steps + 1)
            if x["auto"]:
                auto += trial["matched"]
            else:
                matched += trial["matched"]
        seen.add((version, x["seed"], x["independent"], x["auto"]))
    assert seen == {
        (v, s, b, a)
        for v, orig in [("2.9.1", 82398), ("2.14.0", 82218)]
        for s in (orig, 494803, 117913)
        for b, a in ((True, False), (False, False), (True, True))
    }
    assert matched == 8820 and auto == 4410


def main():
    if not __debug__:
        raise RuntimeError("Run without Python optimization")
    manifest = load("manifest")
    generation(manifest)
    matched, remaining = returns("214")
    assert (matched, remaining) == returns("291")
    verify_guards(remaining)
    overlap()
    trace = load("commands")
    assert trace["device"] == "mps" and trace["replay_sha256"] == [
        hashlib.sha256(struct.pack("<32f", *([i * i + 1] * 16 + [1] * 16))).hexdigest()
        for i in range(24)
    ]
    for kind, n, rel in [("linked", 7, 0), ("relocatable", 10, 11)]:
        abi = load("abi")[kind]
        assert abi["selected"] == ["first", "second"] and len(abi["rejections"]) == n
        assert abi["sha256"] == load("../local30/abi")[kind]["sha256"]
        assert sum(map(len, abi["relocations"].values())) == rel
        for name in abi["selected"]:
            assert sorted(abi["entries"][name]) == [[0, 0, 8], [1, 8, 4], [2, 16, 8]]
        for tag in ("214", "291"):
            r = load(tag + "-" + kind)
            assert r["checks"] == r["counts"]["compiler/llvm_metal"] == 8
    for tag, version, skipped in [("291", "2.9.1", 9), ("214", "2.14.0", 18)]:
        assert manifest["suite"][version] == dict(tests=1306, skipped=skipped, ok=True)
        for name, n in [("geometry", 81), ("sparse", 18)]:
            result = load(name + "-" + tag)
            assert len(result["rows"]) == n and result["torch"] == version
            assert all(0 <= v < 4e-6 for row in result["rows"] for v in row["errors"])
            if name == "geometry":
                assert sum(result["counts"].values()) == 108
            else:
                assert result["counts"]["compiler/llvm_metal"] == 36
                assert result["files"] == load("sparse-291")["files"]
    print(
        "Pythia 8820/8820, 24 MPS replays, 162 geometry checks, 72 sparse calls, 7680 tiles, 32 binary checks, 134/259 returns"
    )


if __name__ == "__main__":
    main()
