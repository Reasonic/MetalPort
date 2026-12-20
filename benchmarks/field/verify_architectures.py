"""Audit complete per-target machine-code replays without requiring a GPU.

The optional --root checks the built binaries and PTX against the manifests.
The report audit checks coverage and accounting. Numerical comparisons and
the assertions for each rejected launch happen in the original replay.
"""

import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import re

from .architectures import ENTRY_PREFIX, fingerprint, inventory
from .binary import FORMATS, PANELS
from .architecture_order import variations
from .verify import read


def order_control(report, control):
    """Require a repeated-input control for any layout-dependent maxima."""
    changes = variations(report)
    if not changes:
        return 0
    assert control and control["software"] == report["software"]
    seen = set()
    observed = {key: {fmt: set() for fmt in FORMATS[3:]} for key in changes}
    repeat = control["repeat"]
    assert type(repeat) is int and repeat >= 32
    for row in control["rows"]:
        key = (row["panel"], row["id"])
        assert key in changes and set(row["hist"]) == set(FORMATS[3:])
        entry = (*key, row["seed"], row["trial"])
        assert entry not in seen
        seen.add(entry)
        for layout, values in row["hist"].items():
            assert values and sum(n for err, n in values) == repeat
            assert all(
                type(n) is int and n > 0 and 0 <= err <= 3e-5 for err, n in values
            )
            observed[key][layout].update(err for err, n in values)
    expected = set()
    for key, errors in changes.items():
        assert key in (("primary", 150), ("reserve", 58))
        for j in range(report["pairs"]):
            for i in range(4 if key[0] == "primary" else 6):
                expected.add((*key, report["seed"] + 2 * j, i))
        assert max(errors) <= 3e-5
        # Require variability for the same input within each layout, not
        # just a difference between two layouts or independent seeds.
        for fmt, values in observed[key].items():
            assert any(
                len(r["hist"][fmt]) > 1
                for r in control["rows"]
                if (r["panel"], r["id"]) == key
            )
            assert max(errors) <= max(values)
    assert seen == expected
    return 2 * len(seen) * repeat


def audit(report, *, root=None, control=None):
    if not __debug__:
        raise RuntimeError("Replay verification requires assertions")
    arch, pairs = report["arch"], report["pairs"]
    assert arch in ENTRY_PREFIX and type(pairs) is int and pairs > 0
    assert type(report["seed"]) is int and report["guard_seed"] == 984173
    assert report["implicit_fallback"] is False
    assert re.fullmatch("[0-9a-f]{64}", report["software"]["runtime_sha256"])
    assert set(report["inputs"]) == set(PANELS)
    for panel in PANELS:
        inputs = report["inputs"][panel]
        original = read("nvrtc" + ("-reserve" if panel == "reserve" else ""))
        assert inputs["manifest"] == original["manifest"]
        assert re.fullmatch("[0-9a-f]{64}", inputs["files_sha256"])
        if root:
            assert inventory(root, arch, panel) == inputs

    assert report.get("format", "machine") in ("machine", "ptx")
    ptx_only = report.get("format") == "ptx"
    versions = {row.get("nvrtc", "12.6.77") for row in report["inputs"].values()}
    assert (
        versions == {"12.8.93"}
        and arch in (100, 101, 120)
        or versions == {"12.6.77"}
        and not ptx_only
    )
    layouts = ("ptx",) if ptx_only else FORMATS[3:]
    probes = report["probes"]
    assert len(probes) == len({p["sha256"] for p in probes}) == (0 if ptx_only else 50)
    for i, trial in enumerate(probes):
        digest = trial["sha256"]
        assert re.fullmatch("[0-9a-f]{64}", digest)
        if root:
            assert (
                fingerprint((root / "bin" / "probes" / f"{i}.cubin").read_bytes())
                == digest
            )
        expected = dict(launches=2, guards=2, max_abs=0)
        assert trial == dict(
            expected, changed=expected, corrupt_rejected=2, sha256=digest
        )

    rows = report["results"]
    assert len(rows) == 400 * len(layouts)
    assert [(r["panel"], r["layout"], r["id"]) for r in rows] == [
        (panel, layout, i) for panel in PANELS for layout in layouts for i in range(200)
    ]
    counts = Counter()
    errors = []
    bare = {}
    for row in rows:
        key = row["panel"], row["id"]
        extra = row.get("supplemented", [])
        assert extra == sorted(set(extra))
        assert all(type(i) is int and 0 <= i < pairs for i in extra)
        # Two field programs run additional launch configurations per seed.
        width = {("primary", 150): 4, ("reserve", 58): 6}.get(key, 2)
        assert type(row["launches"]) is int and row["launches"] == width * pairs + len(
            extra
        )
        assert type(row["guards"]) is int and row["guards"] >= pairs
        error = row["max_abs"]
        assert type(error) in (float, int) and math.isfinite(error) and error >= 0
        if row["layout"] == layouts[0]:
            bare[key] = row
        else:
            assert bare[key] == dict(row, layout="cubin", max_abs=bare[key]["max_abs"])
        counts.update(
            launches=row["launches"], guards=row["guards"], supplemental=len(extra)
        )
        errors.append(error)
    controls = order_control(report, control)
    return dict(
        controls=controls,
        arch=arch,
        pairs=pairs,
        seed=report["seed"],
        software=report["software"],
        kernels=len(bare),
        layouts=len(layouts),
        **counts,
        max_abs=max(errors),
        probe_launches=4 * len(probes),
        probe_guards=4 * len(probes),
        rejected_images=2 * len(probes),
    )


def read_report(path):
    # Hash uncompressed report bytes so that controls remain tied to the
    # original run even if the report is archived differently.
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as stream:
            data = stream.read(16 * 1024 * 1024 + 1)
        if len(data) > 16 * 1024 * 1024:
            raise ValueError("Compressed replay report is too large")
        return data
    return path.read_bytes()


def matrix(paths, root=None):
    """Do not pool repeated invocations, incomplete builds, or mixed seeds."""
    results = []
    inputs = {}
    builds = {}
    for path in paths:
        raw = read_report(path)
        report = json.loads(raw)
        arch = report["arch"]
        control = None
        if variations(report):
            control = json.loads(read_report(path.parent / "order" / path.name))
            assert control["replay"] == fingerprint(raw)
        data = audit(report, root=root / f"sm{arch}" if root else None, control=control)
        assert inputs.setdefault(arch, report["inputs"]) == report["inputs"]
        version = data["software"]["torch"]
        assert builds.setdefault(version, data["software"]) == data["software"]
        results.append(dict(data, report_sha256=fingerprint(raw)))
    assert len({r["layouts"] for r in results}) == 1
    assert (
        len(
            {
                v.get("nvrtc", "12.6.77")
                for panels in inputs.values()
                for v in panels.values()
            }
        )
        == 1
    )
    assert results and len({(r["pairs"], r["seed"]) for r in results}) == 1
    assert Counter((r["arch"], r["software"]["torch"]) for r in results) == Counter(
        (a, b) for a in inputs for b in builds
    )
    fields = (
        "launches",
        "guards",
        "supplemental",
        "probe_launches",
        "probe_guards",
        "rejected_images",
    )
    assert len({tuple(row[k] for k in fields) for row in results}) == 1
    return dict(
        inputs=inputs,
        runs=results,
        totals={k: sum(row[k] for row in results) for k in (*fields, "controls")},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    print(json.dumps(matrix(args.reports, args.root), indent=2))
