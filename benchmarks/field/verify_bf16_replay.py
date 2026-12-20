"""Audit saved BF16 runs, including the original failures and matched prefixes."""

from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from .verify_prefix import TRANSFORMERS

ROOT = Path(__file__).resolve().parents[2] / "evidence/field/bf16-replay"
SOURCE = ROOT.parent / "continuity/decode-controls.json"
CONTROL = {
    r["name"]: r
    for r in json.loads(SOURCE.read_bytes())["rows"]
    if not r["passed"] and r["dtype"] == "bfloat16"
}
LOCK = {}
for file in ("transfer-lock.json", "decode-lock.json"):
    LOCK.update(json.loads(Path(__file__).with_name(file).read_bytes()))

# Hidden KV width equals the number of key/value heads times head dimension.
SHAPES = {
    "neo": (12, 768),
    "gpt": (6, 768),
    "med": (24, 1024),
    "coder": (24, 128),
    "q3": (28, 1024),
    "pythia": (24, 1024),
    "code": (20, 64),
    "bloomz": (24, 1024),
    "smol": (32, 320),
    "swallow": (12, 512),
    "small": (30, 192),
    "q2": (24, 128),
}


def digest(value):
    assert re.fullmatch("[0-9a-f]{64}", value)
    return value


def positive(x):
    assert math.isfinite(x) and x > 0


def reports(paths):
    return [
        dict(data=json.loads(f.read_bytes()), sha256=sha256(f.read_bytes()).hexdigest())
        for f in sorted(paths)
    ]


def validate_record(item, mode, runtime):
    if not __debug__:
        raise SystemExit("Run the verifier without -O")
    data = item["data"]
    raw = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
    assert sha256(raw).hexdigest() == digest(item["sha256"])
    model = data["name"]
    version = data["software"]["torch"]
    control = CONTROL[model]
    assert data["software"]["runtime_sha256"] == runtime
    assert data["transformers"] == TRANSFORMERS[version]
    assert data["mode"] == mode and data["implicit_fallback"] is False
    assert data["dtype"] == "bfloat16" and data["impl"] == control["impl"]
    assert data["case"] == control["seed"]
    assert data["weights_sha256"] == LOCK[model]["weights_sha256"]
    assert data["revision"] == LOCK[model]["revision"]
    assert data["limit"] == control["limit"] == 0.012
    if mode == "text":
        assert data["capacity"] == 160 and data["steps"] == 32
    elif mode == "recovery":
        assert (
            version == control["torch"]
            and data["capacity"] == 48
            and data["steps"] == 1
        )
    else:
        if mode != "states":
            assert version == control["torch"]
        assert data["capacity"] == control["capacity"]
        if mode == "states":
            assert data["steps"] == 39
        elif mode == "edges":
            assert (
                data["steps"] == 18 and data["prompt_seed"] == control["seed"] + 10000
            )
        else:
            assert data["steps"] == control["steps"] == 96
    positive(data["elapsed_s"])
    return data, control


def dimensions(case, i):
    return 1 + i % 3, (7 + 11 * i) % (case["capacity"] - 98) + 2


def baseline(item, runtime):
    data, ctrl = validate_record(item, "baseline", runtime)
    assert data["reproduced"] is True
    assert ctrl["auto"] and ctrl["journal"] and ctrl["oracle"] and not ctrl.get("live")
    assert len(data["rows"]) == ctrl["trials"] == 6
    for i, r in enumerate(data["rows"]):
        assert (r["batch"], r["prompt"]) == dimensions(ctrl, i)
        assert r["positions"] == 97 * r["batch"]
        assert 0 <= r["choices"] <= r["positions"] and 0 <= r["worst_step"] <= 96
        assert 0 <= r["worst"] < math.inf
        for k in (
            "trace",
            "input",
            "history",
            "replay_history",
            "reference_choice",
            "reference",
        ):
            digest(r[k + "_sha256"])
    assert sum(r["positions"] for r in data["rows"]) == ctrl["total"] == 1164
    assert (
        sum(r["choices"] for r in data["rows"])
        == data["matched"]
        == ctrl["oracle_matched"]
        < 1164
    )
    assert (
        max(r["worst"] for r in data["rows"])
        == data["worst"]
        == ctrl["oracle_error"]
        >= 0.012
    )
    return data["matched"]


def schedules(data):
    assert len(data["schedules"]) == (1 if data["mode"] == "text" else 3)
    positive(data["capture_s"])
    assert data["capture_s"] < data["elapsed_s"]
    for b, s in enumerate(data["schedules"], 1):
        assert s["attention_sites"] == SHAPES[data["name"]][0] < s["projections"]
        assert s["reduced_lengths"] == 0
        events = s["refresh"]
        assert events == sorted(set(events)) and all(
            1 < n <= data["capacity"] for n in events
        )
        for key in ("projection_boundaries", "tiles"):
            assert s[key] == sorted(set(s[key]))
            for m in s[key]:
                assert 1 < m <= 32
                n = (m + b - 1) // b
                if 1 < n <= data["capacity"]:
                    assert n in events
        assert s["tiles"] and set(s["tiles"]) <= {16, 32}
        last = min(data["capacity"], (max(s["tiles"]) + b - 1) // b)
        assert set(range(2, last + 1)) <= set(events)


def check_cache(name, state, b, length):
    layers, width = SHAPES[name]
    assert (
        state["layers"] == layers
        and state["elements"] == layers * 2 * b * width * length
    )
    assert state["equal"] is True and state["logits_equal"] is True
    assert digest(state["state_sha256"]) == digest(state["reference_sha256"])


def check_trial(data, r, kind, totals):
    b, n, steps = r["batch"], r["prompt"], r["steps"]
    assert 1 <= b <= len(data["schedules"])
    assert 0 < n <= data["capacity"] - steps and steps == data["steps"]
    events = data["schedules"][b - 1]["refresh"]
    assert [w for w in events if n < w <= n + steps] == r["refresh"]
    inc = r["incremental"]
    assert inc > 0 and steps == inc + len(r["refresh"])
    positions = b * (steps + 1)
    assert r["positions"] == r["matched"] == positions
    # The reproduction CLI uses the historical gate. A claim of exact
    # agreement in this archived report requires the entire score vector.
    assert r["exact"] == positions and r["worst"] == 0.0
    assert r["passed"] is True and 0 <= r["worst"] < data["limit"]
    assert 0 <= r["worst_step"] <= steps
    assert digest(r["decision_sha256"]) == digest(r["reference_choice_sha256"])
    digest(r["input_sha256"])
    digest(r["history_sha256"])
    for k in ("prefill_ms", "append_ms"):
        positive(r[k])
    totals.update(
        trials=1,
        positions=positions,
        matched=r["matched"],
        exact=r["exact"],
        incremental=inc,
        refresh=len(r["refresh"]),
        appends=steps,
    )
    if kind == "replay":
        assert "cache" not in r
    else:
        state = r["cache"]
        check_cache(data["name"], state, b, n + steps)
        totals.update(caches=1, elements=state["elements"])


def check(item, base, runtime, totals):
    data, ctrl = validate_record(item, "check", runtime)
    assert data["baseline_sha256"] == base["sha256"]
    assert data["software"] == base["data"]["software"]
    schedules(data)
    assert len(data["replay"]) == len(data["generate"]) == 6
    for i, old in enumerate(base["data"]["rows"]):
        for kind in ("replay", "generate"):
            row = data[kind][i]
            assert (row["batch"], row["prompt"]) == dimensions(ctrl, i)
            assert row["input_sha256"] == old["input_sha256"]
            if kind == "replay":
                assert row["history_sha256"] == old["replay_history_sha256"]
                assert row["reference_choice_sha256"] == old["reference_choice_sha256"]
            check_trial(data, row, kind, totals[kind])


def audit(baselines, checks, runtime):
    assert set(CONTROL) == set(SHAPES) and len(CONTROL) == 12
    base = {item["data"]["name"]: item for item in baselines}
    assert len(base) == len(baselines) == len(checks) == 12
    assert set(base) == {r["data"]["name"] for r in checks} == set(CONTROL)
    assert sum(baseline(item, runtime) for item in baselines) == 13664
    totals = {"replay": Counter(), "generate": Counter()}
    for item in checks:
        check(item, base[item["data"]["name"]], runtime, totals)
    for c in totals.values():
        assert c["trials"] == 72 and c["appends"] == 6912 and c["matched"] == 13968
    return totals


def audit_text(items, runtime):
    coverage = set()
    inputs = {}
    totals = Counter()
    for item in items:
        data, ctrl = validate_record(item, "text", runtime)
        key = data["name"], data["software"]["torch"]
        assert key not in coverage
        coverage.add(key)
        schedules(data)
        assert len(data["text"]) == 4
        prompts = []
        for i, r in enumerate(data["text"]):
            assert r["batch"] == 1
            prompt = r["prompt"], r["input_sha256"]
            prompts.append(prompt)
            assert inputs.setdefault((key[0], i), prompt) == prompt
            check_trial(data, r, "text", totals)
        assert len(set(prompts)) == len(prompts)
    assert coverage == {(name, version) for name in CONTROL for version in TRANSFORMERS}
    assert totals["trials"] == totals["caches"] == 96 and totals["matched"] == 3168
    return totals


def audit_edges(items, runtime):
    totals = Counter()
    assert len(items) == 12 and {item["data"]["name"] for item in items} == set(CONTROL)
    for item in items:
        data, _ = validate_record(item, "edges", runtime)
        schedules(data)
        assert len(data["edges"]) == 6
        for i, r in enumerate(data["edges"]):
            assert r["batch"] == (1, 2, 3, 3, 2, 1)[i]
            assert r["prompt"] == (1 if i < 3 else data["capacity"] - data["steps"])
            check_trial(data, r, "edges", totals)
    assert totals["trials"] == totals["caches"] == 72 and totals["matched"] == 2736
    return totals


def audit_states(items, runtime):
    totals = Counter()
    seen = set()
    inputs = {}
    for item in items:
        data, _ = validate_record(item, "states", runtime)
        key = data["name"], data["software"]["torch"]
        assert key not in seen
        seen.add(key)
        schedules(data)
        assert len(data["states"]) == 3
        layers, width = SHAPES[data["name"]]
        for b, row in enumerate(data["states"], 1):
            n = row["prefixes"]
            assert n == 40 and row["batch"] == b and row["passed"] is True
            assert row["elements"] == n * (n + 1) * b * layers * width
            prompt = digest(row["input_sha256"])
            assert inputs.setdefault((key[0], b), prompt) == prompt
            assert digest(row["state_sha256"]) == digest(row["reference_sha256"])
            assert row["different_cache"] == [] and row["different_logits"] == []
            events = data["schedules"][b - 1]["refresh"]
            assert row["refreshes"] == sum(x <= n for x in events)
            assert 0 < row["incremental"] == n - 1 - row["refreshes"]
            totals.update(
                prefixes=n,
                positions=n * b,
                elements=row["elements"],
                incremental=row["incremental"],
                refresh=row["refreshes"],
            )
    assert seen == {(name, version) for name in CONTROL for version in TRANSFORMERS}
    assert totals["prefixes"] == 2880 and totals["positions"] == 5760
    return totals


def audit_timing(items, baseline_items, runtime):
    from statistics import median

    base = {item["data"]["name"]: item for item in baseline_items}
    assert len(items) == 2 and {item["data"]["name"] for item in items} == {
        "neo",
        "pythia",
    }
    stats = {}
    for item in items:
        data, ctrl = validate_record(item, "timing", runtime)
        schedules(data)
        name = data["name"]
        original = base[name]
        assert original["sha256"] == data["baseline_sha256"]
        assert data["software"] == original["data"]["software"]
        assert len(data["timing"]) == 2
        for trial, r in zip((0, 2), data["timing"]):
            assert r["trial"] == trial
            b, n = dimensions(ctrl, trial)
            assert (b, n) == (r["batch"], r["prompt"])
            old = original["data"]["rows"][trial]
            assert r["trace_sha256"] == old["trace_sha256"]
            kinds = ["cached", "aligned", "full"]
            samples = {k: [] for k in kinds}
            assert len(r["rounds"]) == 3
            for i, run in enumerate(r["rounds"]):
                assert [e["kind"] for e in run] == kinds[i:] + kinds[:i]
                for m in run:
                    kind = m["kind"]
                    positive(m["mean_ms"])
                    samples[kind].append(m["mean_ms"])
                    if kind == "cached":
                        assert (
                            m["matched"] == old["choices"] and 0 <= m["exact"] <= b * 97
                        )
                    else:
                        assert m["exact"] == m["matched"] == b * 97
            stats[(name, b)] = {k: median(samples[k]) for k in kinds}
    return stats


def audit_recovery(items, runtime):
    totals = Counter()
    assert len(items) == 12 and {item["data"]["name"] for item in items} == set(CONTROL)
    for item in items:
        data, _ = validate_record(item, "recovery", runtime)
        schedules(data)
        assert len(data["recovery"]) == 3
        events = data["schedules"][1]["refresh"]
        for kind, row in zip(("refresh", "append", "resize"), data["recovery"]):
            assert row["kind"] == kind and row["passed"] is True
            b, n = row["batch"], row["length"]
            if kind == "resize":
                assert (b, n) == (3, 15)
            else:
                assert b == 2 and n == next(
                    x for x in range(4, 48) if (x in events) == (kind == "refresh")
                )
            check_cache(data["name"], row["cache"], b, n)
            totals[kind] += 1
    return totals


def package():
    info = json.loads((ROOT / "package.json").read_bytes())
    assert info["files"] == 231
    digest(info["wheel_sha256"])
    assert set(info["tests"]) == set(TRANSFORMERS)
    for version, r in info["tests"].items():
        assert r["total"] == 1255 and r["skipped"] == (1 if version == "2.9.1" else 18)
        digest(r["log_sha256"])
        positive(r["elapsed_s"])
    return digest(info["runtime_sha256"])


def main():
    if not __debug__:
        raise SystemExit("Enable assertions")
    runtime = package()

    def read(mode):
        return json.loads((ROOT / (mode + ".json")).read_bytes())

    totals = audit(read("baseline"), read("check"), runtime)
    totals["text"] = audit_text(read("text"), runtime)
    totals["edges"] = audit_edges(read("edges"), runtime)
    totals["states"] = audit_states(read("states"), runtime)
    totals["recovery"] = audit_recovery(read("recovery"), runtime)
    totals["timing"] = audit_timing(read("timing"), read("baseline"), runtime)
    from .verify_causal_replay import audit as fp32_audit

    fp32 = fp32_audit(read("fp32"), "main")
    assert fp32["runtime"] == runtime and fp32["exact"] == 6208 and fp32["runs"] == 64
    totals["fp32"] = fp32
    for kind, stats in totals.items():
        print(kind, dict(stats))


if __name__ == "__main__":
    main()
