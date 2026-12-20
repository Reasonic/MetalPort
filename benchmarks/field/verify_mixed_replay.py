"""Offline consistency checks for mixed decoder, callable and event reports."""

from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from .verify_bf16_replay import (
    CONTROL,
    LOCK,
    SHAPES,
    TRANSFORMERS,
    audit as audit_bf16,
    digest,
    positive,
    schedules,
)


ROOT = Path(__file__).resolve().parents[2] / "evidence/field/mixed-replay"
TYPES = ("float32", "bfloat16")
STAGES = {
    "start": [1, 6, 17, 191],
    "limit": [2, 7, 18, 192],
    "retry": [3, 7, 19, 192],
    "fork": [19, 3, 19, 7],
    "split": [20, 4, 20, 8],
    "refill": [20, 11, 20, 3],
    "shrink": [11, 20],
}


def read(name):
    return json.loads((ROOT / (name + ".json")).read_bytes())


def record(item, runtime):
    if not __debug__:
        raise SystemExit("Run without -O")
    data = item["data"]
    raw = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
    assert sha256(raw).hexdigest() == digest(item["sha256"])
    software = data["software"]
    assert software["runtime_sha256"] == runtime and software["os"] == "macOS"
    assert data["implicit_fallback"] is False
    version = software["torch"]
    if "torch_revision" not in data:
        assert data["transformers"] == TRANSFORMERS[version]
    return data, version


def cache(state, name, lengths, totals):
    layers, width = SHAPES[name]
    assert state["bad"] == []
    assert state["elements"] == 2 * layers * width * sum(lengths)
    assert digest(state["state_sha256"]) == digest(state["reference_sha256"])
    totals.update(
        cache_checks=1, cache_rows=len(lengths), cache_elements=state["elements"]
    )


def audit_mixed(items, runtime, revised):
    text = {
        (d["name"], d["software"]["torch"]): d["text"]
        for item in read("../bf16-replay/text")
        for d in [item["data"]]
    }
    totals = Counter()
    expected = set(product(CONTROL, TRANSFORMERS, TYPES))
    for item in items:
        data, version = record(
            item, revised if item["data"]["dtype"] == "float32" else runtime
        )
        name, dtype = data["name"], data["dtype"]
        expected.remove((name, version, dtype))
        assert data["passed"] is True and data["capacity"] == 192
        assert data["impl"] == CONTROL[name]["impl"]
        for k in ("revision", "weights_sha256"):
            assert data[k] == LOCK[name][k]
        positive(data["capture_s"])
        positive(data["elapsed_s"])
        assert data["capture_s"] < data["elapsed_s"]
        a = data["alignment"]
        assert a["attention_sites"] == SHAPES[name][0] < a["projections"]
        events = a["refresh"]
        assert events == sorted(set(events)) and all(1 < n <= 192 for n in events)
        if dtype == "bfloat16":
            schedules(dict(data, mode="text", schedules=[a]))
        else:
            assert 0 <= a["reduced_lengths"] <= 192
        r = data["mixed"]
        start = r["start"]
        original = text[name, version]
        assert start == [v["prompt"] for v in original] and len(set(start)) > 1
        assert r["inputs"] == [v["input_sha256"] for v in original]
        assert len(start) == len(r["history"]) == 4
        assert len(set(map(digest, r["history"]))) == 4
        assert r["steps"] == r["paused"] == 64
        assert r["paused_rows"] == [3, 2, 1, 0] * 16
        assert r["end"] == [n + 48 for n in start] and max(r["end"]) <= 192
        assert r["positions"] == r["exact"] == r["choices"] == 196
        assert r["worst"] == 0 and r["failures"] == []
        assert digest(r["scores_sha256"]) == digest(r["reference_sha256"])
        assert r["refresh"] == sum(n < e <= n + 48 for n in start for e in events)
        assert r["incremental"] == 192 - r["refresh"] > 0
        for c, t in zip(r["caches"], (0, 32, 64), strict=True):
            assert c["step"] == t and c["lengths"] == [n + t * 3 // 4 for n in start]
            cache(c, name, c["lengths"], totals)
        changes = data["lifecycle"]
        assert changes["rollback"] == ["overflow", "late_index"]
        for c, (label, lengths) in zip(changes["checks"], STAGES.items(), strict=True):
            assert c["label"] == label and c["lengths"] == lengths
            assert c["exact"] == c["choices"] == len(lengths)
            cache(c["cache"], name, lengths, totals)
            totals.update(lifecycle=len(lengths))
        totals.update(
            runs=1,
            exact=r["exact"],
            pauses=r["paused"],
            incremental=r["incremental"],
            refresh=r["refresh"],
            rejected=2,
        )
    assert not expected, expected
    return totals


def audit_boundaries(items, runtime):
    expected = set(product(CONTROL, TRANSFORMERS, TYPES))
    totals = Counter()
    histories = {}
    for item in items:
        d, version = record(item, runtime)
        name = d["name"]
        expected.remove((name, version, d["dtype"]))
        assert d["capacity"] == 264 and d["impl"] == CONTROL[name]["impl"]
        for k in ("revision", "weights_sha256"):
            assert d[k] == LOCK[name][k]
        a = d["alignment"]
        assert a["attention_sites"] == SHAPES[name][0] < a["projections"]
        assert a["refresh"] == sorted(set(a["refresh"])) and all(
            1 < e <= 264 for e in a["refresh"]
        )
        lengths = [9, 61, 125, 253]
        refresh = 0
        for t, row in enumerate(d["checks"]):
            for i in range(4):
                if t and (i + t) % 5:
                    lengths[i] += 1
                    refresh += int(lengths[i] in a["refresh"])
            assert row["step"] == t and row["lengths"] == lengths
            assert row["exact"] == [True] * 4
            assert digest(row["scores"]) == digest(row["reference"])
            assert len(row["history"]) == 4
            for i, h in enumerate(row["history"]):
                key = (name, i, lengths[i])
                assert histories.setdefault(key, digest(h)) == h
            if t in (0, 5, 12):
                cache(row["cache"], name, lengths, totals)
            else:
                assert row["cache"] == {}
            totals.update(compared=4)
        assert len(d["checks"]) == 13 and lengths == [19, 71, 135, 262]
        assert d["refresh"] == refresh and d["incremental"] == 39 - refresh > 0
        totals.update(runs=1, incremental=d["incremental"], refresh=refresh, pauses=9)
    assert not expected, expected
    return totals


def audit_capture(items, runtime):
    groups = {"visible": "visible-lock.json", "routed": "routing-lock.json"}
    locks = {
        k: json.loads(Path(__file__).with_name(v).read_bytes())
        for k, v in groups.items()
    }
    expected = {
        (group, name, v)
        for group, models in locks.items()
        for name in models
        for v in TRANSFORMERS
    }
    totals = Counter()
    for item in items:
        data, v = record(item, runtime)
        group, name = data["group"], data["name"]
        expected.remove((group, name, v))
        assert (
            data["checkpoint"] == locks[group][name] and data["shape_rejected"] is True
        )
        rows = data["rows"]
        assert len(rows) == len({digest(r["input_sha256"]) for r in rows}) == 4
        assert len({digest(r["outputs"]["sha256"]) for r in rows}) == 4
        first = rows[0]
        full, width = first["stages"]["n"], first["stages"]["width"]
        assert full > 3 and width > 0
        for i, r in enumerate(rows):
            o, s = r["outputs"], r["stages"]
            assert o["elements"] == first["outputs"]["elements"] >= full * width
            assert o["tensors"] == first["outputs"]["tensors"] > 0
            n = (full, 3, full - 1, 1)[i]
            count = ((full + 1) // 2, 0, full - 1, 1)[i]
            assert (s["n"], s["selected"], s["width"]) == (n, count, width)
            assert s["rolled_back"] is True and s["tensors"] == 6
            assert s["elements"] == (count + n + 4 + full) * width
            digest(s["sha256"])
            totals.update(
                calls=1,
                tensors=o["tensors"],
                elements=o["elements"],
                stage_elements=s["elements"],
                rollbacks=1,
            )
        totals.update(exports=1)
    assert not expected, expected
    return totals


def audit_handoff(items, runtime):
    (item,) = items
    data, v = record(item, runtime)
    assert (
        v == "2.14.0"
        and data["torch_revision"] == "08187d9e0fba026dc8217405802ab5381dc88d90"
    )
    widths = dict(q3=1024, q2=896, coder=896, smol=960, small=576, swallow=512)
    totals = Counter()
    for i, (row, name) in enumerate(zip(data["rows"], widths, strict=True)):
        assert (
            row["name"] == name
            and row["weights_sha256"] == LOCK[name]["weights_sha256"]
        )
        shapes = product(TYPES, ((1, 1), (2, 17)))
        for c, (dtype, (b, n)) in zip(row["checks"], shapes, strict=True):
            assert (c["dtype"], c["batch"], c["tokens"]) == (dtype, b, n)
            assert (
                c["seed"] == 6711 + i and c["submissions"] == 32 and c["stable"] is True
            )
            assert c["elements"] == 32 * b * n * widths[name]
            digest(c["input_sha256"])
            assert digest(c["actual_sha256"]) == digest(c["reference_sha256"])
            totals.update(cases=1, submissions=32, elements=c["elements"])
    return totals


def compare_initial(initial, mixed, runtime):
    """Keep the original failing scores visible alongside successful reruns."""
    after = {
        (r["data"]["name"], r["data"]["software"]["torch"]): r["data"]
        for r in mixed
        if r["data"]["dtype"] == "float32"
    }
    assert len(after) == 24
    exact = 0
    for item in initial:
        old, v = record(item, runtime)
        name = old["name"]
        new = after.pop((name, v))
        for k in (
            "revision",
            "weights_sha256",
            "capacity",
            "dtype",
            "impl",
            "transformers",
        ):
            assert old[k] == new[k]
        r = old["mixed"]
        for k in (
            "inputs",
            "history",
            "paused_rows",
            "start",
            "end",
            "reference_sha256",
            "choices",
            "positions",
        ):
            assert r[k] == new["mixed"][k]
        exact += r["exact"]
        if (name, v) == ("swallow", "2.9.1"):
            assert old["passed"] is False and r["exact"] == 116 and r["choices"] == 196
            assert (
                r["failures"][0][:3] == [24, 1, 37]
                and r["worst"] == 6.683442279609153e-06
            )
            assert digest(r["scores_sha256"]) != r["reference_sha256"]
            assert [c["bad"] for c in r["caches"]] == [[], [0, 1, 2], [0, 2]]
            assert (
                37 not in old["alignment"]["refresh"]
                and 37 in new["alignment"]["refresh"]
            )
        else:
            assert old["passed"] is True and r["exact"] == 196
            assert digest(r["scores_sha256"]) == r["reference_sha256"]
            assert (
                old["lifecycle"] == new["lifecycle"]
                and r["caches"] == new["mixed"]["caches"]
            )
    assert not after and exact == 4624
    return dict(initial=exact, revised=4704)


def package_runtime(name, total):
    package = read(name)
    assert package["files"] == 235
    digest(package["wheel_sha256"])
    runtime = digest(package["runtime_sha256"])
    assert set(package["tests"]) == set(TRANSFORMERS)
    for version, test in package["tests"].items():
        assert test["total"] == total and test["skipped"] == (
            3 if version == "2.9.1" else 18
        )
        positive(test["elapsed_s"])
        digest(test["log_sha256"])
    return runtime


def main():
    if not __debug__:
        raise SystemExit("Enable assertions")
    runtime = package_runtime("package", 1274)
    revised = package_runtime("revised", 1275)
    assert revised != runtime
    print("mixed", dict(audit_mixed(read("mixed"), runtime, revised)))
    print("fp32", compare_initial(read("initial"), read("mixed"), runtime))
    print("boundary", dict(audit_boundaries(read("boundary"), runtime)))
    print("capture", dict(audit_capture(read("capture"), runtime)))
    print("handoff", dict(audit_handoff(read("handoff"), runtime)))
    for name, stats in audit_bf16(read("baseline"), read("previous"), runtime).items():
        print(name, dict(stats))


if __name__ == "__main__":
    main()
