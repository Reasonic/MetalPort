"""Compact long M5 run logs without treating repeated inputs as new kernels."""

import argparse
import json
import math
from collections import Counter
from hashlib import sha256
from pathlib import Path

from benchmarks.field.corpus import LOCK, RESERVE
from benchmarks.field.reductions import LOCKS
from benchmarks.field.verify import ROOT, read, runtime

OUT = Path("outputs/field")


def load(name):
    return json.loads((OUT / (name + ".json")).read_bytes())


def write(name, data):
    (ROOT / (name + ".json")).write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


def regression(sha):
    parts = {}
    for name in [
        "U01",
        "U02",
        "U03",
        "U07",
        "kernels",
        "restored",
        "repaired",
        "caller",
        "numerical",
        "extra",
        "hosts",
        "context",
        "wrappers",
        "models-source",
        "models-dynamic",
        "decoders-source",
        "decoders-dynamic",
    ]:
        d = load("final/" + name)
        runtime(d, sha)
        if name in ("caller", "numerical", "extra", "hosts", "context", "wrappers"):
            assert d == load("final/wheel-" + name)
        rows = d["rows"]
        rejected = [r for r in rows if not r.get("compiled", r.get("passed"))]
        assert len(rejected) == dict(kernels=8, restored=1, caller=2).get(name, 0)
        if name == "caller":
            assert {r["id"] for r in rejected} == {104}
        if name == "restored":
            assert rejected[0]["id"] == 5
        parts[name] = dict(
            samples=len(rows), passed=len(rows) - len(rejected), rejected=rejected
        )
    for mode in ("source", "dynamic"):
        for i in (0, 1):
            d = load(f"final/{mode}/rank-{i}")
            runtime(d, sha)
            assert (
                d["physical_gpus"] == 1
                and len(d["prompts"]) == 20
                and len(d["collectives"]) == 200
            )
        loss = load(f"final/{mode}/loss-0")
        assert all(loss[k] for k in ("recovered", "no_reuse", "restored", "untouched"))
        parts[mode] = dict(prompts=20, collectives=200, peer_loss=loss)
    same = []
    for name in (
        "primary-native",
        "primary-cupy",
        "reserve-native",
        "reserve-cupy",
        "callers",
        "extensions",
        "extension-edges",
    ):
        src = load("source-final/" + name)
        wheel = read(name)
        for item in (src, wheel):
            item.pop("elapsed_s", None)
        assert src == wheel
        same.append(name)
    return dict(
        software=read("m5")["software"],
        implicit_fallback=False,
        results=parts,
        source_wheel_match=same,
    )


def cuda_run(name, sha=None):
    d = load(name + ".meta")
    runtime(d, sha)
    assert d["both"] and d["panels"] == [LOCK, RESERVE] and not d["failed"]
    counts = d.pop("passed")
    errors = d.pop("max_abs")
    for panel in ("primary", "reserve"):
        for i in range(200):
            copies = (
                2
                if (panel, i) == ("primary", 150)
                else 3
                if (panel, i) == ("reserve", 58)
                else 1
            )
            assert counts[panel + "/" + str(i)] == d["count"] * copies
    assert len(counts) == 400 and sum(counts.values()) == 403 * d["count"]
    d.update(launches=sum(counts.values()), max_abs=max(errors.values()))
    return d


def reduction(name, suite, count):
    data = load(name)
    runtime(data)
    assert data["manifest"] == LOCKS[suite] and data["count"] == count
    rows = data.pop("rows")
    assert (
        len(rows) == dict(reductions=200, loops=67, **{"reserve-reductions": 57})[suite]
    )
    assert all(
        r["id"] == i and r["passed"] == count and "failure" not in r
        for i, r in enumerate(rows)
    )
    data.update(launches=len(rows) * count, max_abs=max(r["max_abs"] for r in rows))
    return data


def interfaces(name, size, sha=None):
    d = load(name)
    runtime(d, sha)
    assert not d["failures"] and len(d["passes"]) == size
    assert set(d["passes"].values()) == {d["samples"]}
    if d.get("secondary"):
        assert d["secondary"] == {"36": d["samples"]}
    d.update(
        launches=sum(d.pop("passes").values()) + sum(d.get("secondary", {}).values()),
        max_abs=max(d["max_abs"].values()),
        entries=size,
    )
    return d


def development():
    loops = [reduction("loopstress25/r" + str(n), "loops", 96) for n in (32, 128, 256)]
    extra = reduction("loopstress25/rhold", "reserve-reductions", 96)
    per = [reduction("retry22/b" + str(n), "reductions", 640) for n in (1, 4, 8, 16)]
    for item in ("v6/prec", "arrays29/arrays", "hosts28/callers"):
        runtime(load(item))
    assert not load("arrays29/arrays")["failures"]
    assert all(x["count"] == 6200 for x in load("hosts26/callers")["rows"].values())
    assert all(x["count"] == 6000 for x in load("hosts28/callers")["rows"].values())
    return dict(
        cold=cuda_run("duo1"),
        warm=cuda_run("v13/dual"),
        loops=loops,
        hold=extra,
        persistent=per,
        extensions=interfaces("ext/rect21", 200),
        pointwise=interfaces("edge/U02", 200),
        fp64=load("v6/prec"),
        arrays=load("arrays29/arrays"),
        callers=load("hosts28/callers"),
    )


def ranks(folder, sha=None):
    d = load(folder + "/rank-0")
    runtime(d, sha)
    assert d["physical_gpus"] == 1 and d["random_weights"]
    prompts = d.pop("prompts")
    for i in range(1, d["world"]):
        other = load(folder + f"/rank-{i}")
        runtime(other, d["software"]["runtime_sha256"])
        assert (
            other["rank"] == i
            and other["prompts"] == prompts
            and other["collectives"] == d["collectives"]
        )
    assert all(
        math.isfinite(s["relative"])
        and s["match"] == (s["reference"] == s["predicted"])
        for s in prompts
    )
    d.pop("calls")
    d.update(
        batches=len(prompts),
        token_batch_matches=sum(int(p["match"]) for p in prompts),
        max_relative=max(p["relative"] for p in prompts),
        failures=[p for p in prompts if not p["match"] or p["relative"] >= 1e-4],
    )
    return d


def long_attention(name, sha):
    d = load(name + ".meta")
    runtime(d, sha)
    path = OUT / (name + ".jsonl")
    counts = Counter()
    bad = []
    for j, line in enumerate(path.open()):
        row = json.loads(line)
        assert row["seed"] == d["seed"] + j
        counts[row["config"]["n"]] += 1
        if "failure" in row:
            bad.append(row)
        else:
            assert all(math.isfinite(e) for e in row["errors"].values())
    assert d["samples"] == sum(counts.values()) and d["failed"] == len(bad)
    d.update(lengths=counts, failures=bad, hash=sha256(path.read_bytes()).hexdigest())
    return d


def applications(sha):
    results = {}
    for mode in ("source", "dynamic"):
        stage = {}
        for name in ("models", "decoders"):
            run = load("fixed-apps/" + name + "-" + mode)
            runtime(run, sha)
            assert run["mode"] == mode and len(run["rows"]) == 20
            assert all(r["passed"] for r in run["rows"])
            stage[name] = run["rows"]
        ranks = [load(f"fixed-apps/{mode}/rank-{r}") for r in (0, 1)]
        for r, data in enumerate(ranks):
            runtime(data, sha)
            assert (
                data["mode"] == mode
                and data["rank"] == r
                and data["physical_gpus"] == 1
            )
            assert len(data["prompts"]) == 20 and len(data["collectives"]) == 200
            assert data["prompts"] == ranks[0]["prompts"]
        lost = [load(f"fixed-apps/{mode}/loss-{r}") for r in (0, 2)]
        for info in lost:
            assert info["fallback"] == "0" and all(
                info[k] for k in ("untouched", "recovered", "restored", "no_reuse")
            )
        stage["distributed"] = dict(
            prompts=len(ranks[0]["prompts"]),
            collectives=len(ranks[0]["collectives"]),
            max_relative=max(p["relative_error"] for p in ranks[0]["prompts"]),
            peer_loss=lost,
        )
        results[mode] = stage
    generated = read("generate")
    for mode in ("reserve", "packed"):
        logits, ids = (
            (OUT / "last-qwen" / (mode + ".log"))
            .read_text()
            .strip()
            .splitlines()[-1]
            .split(" ", 1)
        )
        record = dict(
            logits_sha256=logits,
            generated=json.loads(ids),
            calls=load("last-qwen/" + mode)["calls"],
        )
        assert record == generated[mode]
        results["qwen-" + mode] = record
    return results


def fix():
    base = load("fixed-source/main")
    sha = runtime(base)
    comp = load("fixed/compatibility")
    assert comp == load("fixed-source/compatibility")
    assert {k: v for k, v in comp.items() if k != "runtime"} == {
        k: v for k, v in read("compatibility").items() if k != "runtime"
    }
    results = {}
    checks = {}
    for mode, prefix in (("fixed", "wheel-"), ("fixed-source", "")):
        assert load("source-latest/" + prefix + "compatibility") == comp
        log = (OUT / "source-latest" / (prefix + "tests.log")).read_text().strip()
        assert log.endswith("OK") and "Ran 768 tests" in log
        checks[mode] = next(
            s for s in log.splitlines() if s.startswith("Ran 768 tests")
        )
    for mode, names in (
        (
            "fixed-source",
            ("main", "held", "callers", "kernels", "guard-native", "extension-edges"),
        ),
        (
            "fixed",
            (
                "primary-native",
                "primary-cupy",
                "reserve-native",
                "reserve-cupy",
                "extensions",
                "guard-cupy",
                "restored",
                "repaired",
            ),
        ),
        (
            "fixed-regression",
            (
                "caller",
                "numerical",
                "extra",
                "context",
                "hosts",
                "wrappers",
                "U01",
                "U02",
                "U03",
                "U07",
                "types",
            ),
        ),
    ):
        for name in names:
            d = load(mode + "/" + name)
            runtime(d, sha)
            before = (
                read(name)
                if (ROOT / (name + ".json")).exists()
                else load("final/" + name)
            )
            for doc in (d, before):
                for field in ("software", "elapsed_s"):
                    doc.pop(field, None)
                if name == "extensions" and not doc.get("secondary"):
                    doc.pop("secondary", None)
            deltas = []
            if name in ("reserve-native", "reserve-cupy", "hosts"):
                for a, b in zip(d["rows"], before["rows"], strict=True):
                    if a == b:
                        continue
                    diff = dict(id=a["id"], before=b.pop("error"), after=a.pop("error"))
                    assert (
                        a == b
                        and a["passed"]
                        and max(diff["before"], diff["after"]) < 3e-5
                    )
                    deltas.append(diff)
            assert d == before, name
            results[name] = dict(
                elements=len(d.get("rows", d.get("passes", {}))), error_changes=deltas
            )
    extra = {}
    for name in ("integer", "double", "sparse"):
        d = load(("fixed/" if name == "sparse" else "fixed-regression/") + name)
        runtime(d, sha)
        assert not d["failed"]
        extra[name] = dict(
            seed=d["seed"],
            count=d["count"],
            entries=len(d["passed"]),
            launches=sum(d["passed"].values()),
        )
    return dict(
        software=base["software"],
        implicit_fallback=False,
        unit=checks,
        comparison=results,
        supplemental=extra,
        applications=applications(sha),
        compatibility_runtime=comp["runtime"],
        compatibility_seed=comp["seed"],
    )


def prior_cupy(sha):
    stem = "long-cuda/cupy"
    meta = load(stem + ".meta")
    runtime(meta, sha)
    failures = [
        json.loads(line) for line in (OUT / (stem + ".jsonl")).read_text().splitlines()
    ]
    assert meta["failed"] == Counter(r["key"] for r in failures)
    assert meta["panels"] == [LOCK, RESERVE] and meta["both"] and meta["cupy"]
    assert len({f["seed"] for f in failures}) == len(failures)
    assert 403 * meta["count"] == sum(meta["passed"].values()) + len(failures)
    meta["launches"] = sum(meta.pop("passed").values()) + len(failures)
    meta["max_abs"] = max(meta["max_abs"].values())
    meta["failures"] = failures
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=["fix", "regression", "development", "ranks", "stress"]
    )
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Requires assertions")
    sha = runtime(read("main"))
    if a.action == "fix":
        write("fix", fix())
    if a.action == "regression":
        write("regression", regression(sha))
    if a.action == "development":
        write("development", development())
    if a.action == "ranks":
        data = {
            k: ranks("ranks-final/" + k, sha)
            for k in ("tie2", "tie4", "soft2", "soft4", "direct2", "direct4")
        }
        for k in ("deep4", "deep2", "route4"):
            data[k] = ranks("ranks4/" + k)
        write("ranks", data)
    if a.action == "stress":
        write(
            "stress",
            dict(
                direct=cuda_run("long-cuda/direct", sha),
                prior=prior_cupy(sha),
                cupy=cuda_run("fixed-long/cupy", runtime(read("fix"))),
                loop64=reduction("loop64/many", "loops", 320),
                wrappers=interfaces("long-extensions/all", 200, sha),
                pointwise=interfaces("long-extensions/triton", 200, sha),
                attention=long_attention("long-context/decode", sha),
                wide=long_attention("fixed-gradients/wide", runtime(read("fix"))),
            ),
        )


if __name__ == "__main__":
    main()
