"""Check saved accelerator comparisons offline, or pack a fresh run with --collect."""

import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / ".cache/rtx/fresh"
OUT = ROOT / "evidence/field/thousand"
LAYOUTS = ("ptx", "cubin", "extension", "source")
LOCKS = {
    "lock": (1000, "78c9cdd81b08744097462b1dabe29353bc10a1aadb3ee36c4df32c187cf56f2c"),
    "holdout": (
        168,
        "fdfa64ab57674527a80dfdaf3b4f0381b2b75336b928453b33c8bcc794ad0af0",
    ),
}


def load_files(root, files):
    return [
        json.loads(line)
        for stem in files
        for line in (root / (stem + ".jsonl")).read_text().splitlines()
    ]


def collect(name):
    if name == "signed":
        return {
            "rtx4070": load_files(DATA, ["fused"]),
            **{
                label: load_files(
                    DATA,
                    [
                        "stressimages" + suffix,
                        "signed" + suffix + "-0",
                        "signed" + suffix + "-500",
                    ],
                )
                for suffix, label in (("29", "m5-2.9.1"), ("214", "m5-2.14.0"))
            },
        }
    reserved = name == "holdout"
    root = DATA / name if reserved else DATA
    rows = {"rtx4070": load_files(root, ["cuda", "ce"])}
    for suffix, label in (("29", "m5-2.9.1"), ("214", "m5-2.14.0")):
        rows[label] = load_files(
            root,
            ["first" + suffix] if reserved else ["images" + suffix, "paired" + suffix],
        )
    return rows


def verify(name, raw, seen):
    stress = name == "signed"
    lock = "lock" if stress else name
    count, sha = LOCKS[lock]
    payload = (HERE / (lock + ".json")).read_bytes()
    assert hashlib.sha256(payload).hexdigest() == sha
    panel = json.loads(payload)
    assert len(panel) == count
    if not stress:
        for r in panel:
            assert r["pattern"] not in seen
            seen.add(r["pattern"])
    assert set(raw) == {"rtx4070", "m5-2.9.1", "m5-2.14.0"}
    expected = {(i, k) for i in range(count) for k in LAYOUTS}

    def index(records):
        data = {(r["i"], r["layout"]): r for r in records}
        assert len(records) == len(data) and data.keys() == expected
        return data

    oracle = index(raw["rtx4070"])
    summary = dict(count=count, repositories=len({r["repo"] for r in panel}), lock=sha)
    if stress:
        summary["signed"] = sum(oracle[i, "ptx"]["signed"] for i in range(count))
        assert summary["signed"] == 980
    for label, rows in raw.items():
        table = index(rows)
        report = {}
        for kind in LAYOUTS:
            exact = 0
            ratios = []
            missed = []
            for i in range(count):
                r = table[i, kind]
                ref = oracle[i, kind]
                assert "error" not in r, (name, label, i, kind, r.get("error"))
                assert r["guards"] == len(panel[i]["sizes"]) and r["seed"] == (
                    912304 if stress else 512304
                )
                if stress:
                    assert r["signed"] == oracle[i, "ptx"]["signed"]
                    assert math.isfinite(r["cpu_ratio"]) and r["cpu_ratio"] >= 0
                    if r["cpu_ratio"] > 1:
                        missed.append(i)
                    assert 0 <= r["original_ratio"] <= 1
                else:
                    assert (
                        r.get("cpu_ratio", 0) <= 1 and r.get("original_ratio", 0) <= 1
                    )
                assert (
                    r["inputs"] == oracle[i, "ptx"]["inputs"]
                    and r["image"] == ref["image"]
                )
                for key in ("inputs", "image", "output"):
                    assert re.fullmatch("[0-9a-f]{64}", r[key])
                assert all(math.isfinite(r[k]) and r[k] >= 0 for k in ("cpu", "cuda"))
                if label != "rtx4070":
                    assert 0 <= r["tolerance_ratio"] <= 1
                    ratios.append(r["tolerance_ratio"])
                    exact += int(r["output"] == ref["output"])
            stats = dict(
                passed=count - len(missed),
                max_abs_cpu=max(table[i, kind]["cpu"] for i in range(count)),
            )
            if stress:
                stats.update(fp64_exceptions=missed)
            if ratios:
                stats["cuda_matches"] = len(ratios)
                stats.update(
                    exact=exact,
                    max_fraction=max(ratios),
                    max_fraction_case=ratios.index(max(ratios)),
                )
            report[kind] = stats
        summary[label] = report
    return summary


def main(save=False):
    if not __debug__:
        raise RuntimeError("Verification needs assertions")
    seen = set(json.loads((HERE / "excluded.json").read_bytes()))
    assert len(seen) == 1128
    baseline = json.loads(gzip.decompress((OUT / "before.json.gz").read_bytes()))
    assert len(baseline) == 2000
    assert {(r["i"], r["layout"]) for r in baseline} == {
        (i, k) for i in range(1000) for k in ("ptx", "cubin")
    }
    assert all(
        r["seed"] == 512304 and r["error"].startswith("Unsupported ") for r in baseline
    )
    reports = {}
    buffers = {}
    for name in (*LOCKS, "signed"):
        path = OUT / (name + ".json.gz")
        rows = collect(name) if save else json.loads(gzip.decompress(path.read_bytes()))
        reports[name] = verify(name, rows, seen)
        if save:
            buffers[path] = gzip.compress(
                json.dumps(rows, separators=(",", ":")).encode(), mtime=0
            )
    path = OUT / "summary.json"
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        for destination, data in buffers.items():
            destination.write_bytes(data)
        path.write_text(json.dumps(reports, indent=2) + "\n")
    else:
        assert reports == json.loads(path.read_text())
    for name, report in reports.items():
        print(
            name, report["count"], "paired GPU matches per interface on each M5 build"
        )
        if name == "signed":
            for gpu in ("rtx4070", "m5-2.9.1", "m5-2.14.0"):
                print(
                    gpu,
                    "also within FP64 tolerance",
                    {k: report[gpu][k]["passed"] for k in LAYOUTS},
                )


if __name__ == "__main__":
    main(sys.argv[1:] == ["--collect"])
