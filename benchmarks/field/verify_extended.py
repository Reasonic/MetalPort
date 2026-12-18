"""Audit the extended compatibility summaries offline using only Python."""
from collections import Counter
import json
from pathlib import Path


EVIDENCE = Path(__file__).resolve().parents[2] / "evidence" / "field"


def read(name):
    return json.loads((EVIDENCE / (name + ".json")).read_bytes())


def check_generation():
    data = read("graph-generation")
    controls = {}
    for stage, matching in (("sigmoid_product", 80), ("division", 82), ("rounded_division", 96)):
        runs = data[stage]
        assert len(runs) == 12
        keys = set()
        for run in runs:
            key = run["software"]["torch"], run["model"], run["dtype"]
            assert key not in keys
            keys.add(key)
            control = run["weights_sha256"], run["eager_tokens_sha256"]
            assert controls.setdefault(key, control) == control
            assert run["prompts"] == 8 and run["tokens"] == 128
            assert run["replays"] == run["layers"] * 8 * 127
            assert len(run["prefixes"]) == len(run["errors"]) == 8
            assert run["max_relative"] == max(run["errors"])
            assert run["token_matches"] == run["prefixes"].count(128)
            assert run["prompts_passed"] == sum(
                n == 128 and err <= run["limit"] for n, err in zip(run["prefixes"], run["errors"]))
            if stage == "rounded_division":
                assert run["max_relative"] == 0
                assert run["eager_tokens_sha256"] == run["replay_tokens_sha256"]
        assert sum(r["token_matches"] for r in runs) == matching
        assert sum(r["replays"] for r in runs) == 316992
    assert len(controls) == 12
    assert len(data["gemma_nonfinite"]) == 2
    assert all(r["failure"]["stage"] == "eager" and r["replays"] == 0
               for r in data["gemma_nonfinite"])
    assert len(data["gemma_transfer"]) == 4
    assert sum(r["prompts_passed"] for r in data["gemma_transfer"]) == 24
    assert len(data["projection_only"]) == 6
    for r in data["projection_only"]:
        assert r["projections"] and r["prompts_passed"] == 8 and r["tokens"] == 64
        assert r["replays"] == r["layers"] * 3 * 8 * 63
        assert r["eager_tokens_sha256"] == r["replay_tokens_sha256"]
        assert r["max_relative"] == 0


def main():
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled")
    pkg = read("installed")
    wheel = pkg["builds"]["wheel6"]
    assert wheel["tests"]["passed"] == pkg["source_tests_final"]["passed"] == 826
    assert sum(s["passes"] for s in wheel["compatibility"]["suites"].values()) == 400
    assert sum(r["passes"] for r in pkg["source_compatibility"]["suites"].values()) == 400
    assert pkg["graph_cli"] == pkg["graph_cli_214"] and pkg["graph_cli"]["cuda_graph/graph"] == 1
    assert pkg["panels"]["passed"] and len(pkg["exchanges"]) == 2
    assert all(r["valid"] == 20801 and r["rejected"] == 7 for r in pkg["exchanges"])
    assert pkg["literal"]["compiled"] == 192 and pkg["repairs"]["compiled"] == 200
    assert pkg["numerical"]["passed"] == 42
    assert pkg["restored"]["compiled"] == 199
    assert [r["id"] for r in pkg["restored"]["failed"]] == [5]
    assert [r["id"] for r in pkg["restored"]["expected_rejections"]] == [104, 104]
    assert sum(r["checks"] for r in pkg["reductions"].values()) == 138520
    assert all(not r["failed"] for r in pkg["reductions"].values())
    for build in ("0", "1"):
        for tag, expected in (("confirm", 59904), ("extra", 70272)):
            models = pkg["modules"]["final-" + tag + build]["reports"]
            assert sum(m["replays"] for m in models) == expected
            assert all(m["state_exact"] and m["addresses_stable"] and not m["failed"] for m in models)
        problem, = pkg["modules"]["final-problem" + build]["reports"]
        assert sum(r["nonfinite_replays"] for r in problem["failed"]) == 25
        rows = pkg["sdpa"]["final-sdpa" + build]["results"]
        assert sum(r["replays"] for r in rows if r["passed"]) == 9216
    compiler = read("extended-compiler")
    assert compiler["direct"]["launches"] == compiler["cupy"]["launches"] == 1450800
    paired = compiler["paired_ptx"]
    assert paired["same_error_and_guards"]
    for mode in ("single", "bundled"):
        assert paired[mode]["guard_rejections"] == 929 and paired[mode]["launches"] == 103168
    groups = list(compiler["attention"].values())
    assert sum(r["count"] for r in groups) + pkg["wide"]["samples"] == 77198
    assert not any(r["failed"] for r in groups + [pkg["wide"]])
    a = read("activation-pairs")
    eager, precise = a["runs"]
    assert a["paired"] == 10240 and len(eager["failures"]) == 10 and not precise["failures"]
    assert all(row["changed"] for row in eager["failures"])
    ranks = read("local-routing")["groups"].values()
    errors = Counter()
    for group in ranks:
        assert group["batches"] == group["token_matches"]
        errors[group["compensated"]] += len(group["errors"])
    assert errors == {False: 5, True: 6}
    check_generation()
    print("Extended compiler, routing, attention and replay summaries verified")


if __name__ == "__main__":
    main()
