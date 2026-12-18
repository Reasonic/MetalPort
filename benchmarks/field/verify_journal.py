"""Audit the paired exclusive-state measurements and prompt checks."""

import argparse
from pathlib import Path
import json
import shlex
from statistics import median

from .verify_decode import HERE, SEEN, FRESH, decode, training, updates, read

REPORT = HERE.parents[1] / "evidence/field/journal.json"


def full_model(data):
    rows = decode(data)["rows"]
    assert data["steps"] == 16 and data["capacity"] == 1024 and data["seed"] == 37184
    assert data["scores"] and data["weights"] and data["dtype"] == "float32"
    for row, source in zip(rows, data["rows"], strict=True):
        row["journal_snapshots"] = source["journal_snapshots"]
        row["journal_spans"] = source["journal_spans"]
        assert [r["batch"] for r in source["runs"]] == [1, 2, 3]
        row["decode_ms"] = {}
        for mode in ("eager", "replay"):
            samples = [r[mode + "_ms"][1:] for r in source["runs"]]
            assert all(len(v) == 16 and min(v) > 0 for v in samples)
            row["decode_ms"][mode] = median(x for group in samples for x in group)
    return sorted(rows, key=lambda r: r["name"])


def commands(path, tag, alt, views):
    """Emit one reproducible test plan per PyTorch build."""

    def issue(module, key, *args):
        print(
            shlex.join(
                [
                    "python",
                    "-m",
                    "benchmarks.field." + module,
                    str(path / f"{key}.json"),
                    *map(str, args),
                ]
            )
        )

    print("export PYTORCH_ENABLE_MPS_FALLBACK=0")
    print(shlex.join(["mkdir", "-p", str(path)]))
    for kind in () if views else ("cache", "model"):
        for key in ("stage1", "journal1", "journal2", "stage2"):
            extra = ["--journal"] if key.startswith("journal") else []
            reverse = key.endswith("2")
            if kind == "cache":
                issue(
                    "cache_commit",
                    tag + alt + key,
                    *extra,
                    *(["--reverse"] if reverse else []),
                )
            else:
                names = ["pythia", "small"] if reverse else ["small", "pythia"]
                issue(
                    "cache_decode",
                    tag + "lm" + alt + key,
                    *names,
                    "--steps",
                    16,
                    "--trials",
                    3,
                    "--capacity",
                    1024,
                    "--seed",
                    37184,
                    "--weights",
                    "--scores",
                    *extra,
                    "--fetch",
                )
    for key, models, dtype in (("seen", SEEN, "float32"), ("fresh", FRESH, "bfloat16")):
        issue(
            "cache_decode",
            tag + key + alt,
            *models,
            "--steps",
            32,
            "--capacity",
            128,
            "--prompts",
            "--weights",
            "--scores",
            "--journal",
            "--dtype",
            dtype,
            "--fetch",
        )
    issue("cache_rollback", tag + "rollback" + alt)
    if views:
        issue("cache_rollback", tag + "views" + alt, "--views")
        for model in ("q2", "coder"):
            issue(
                "cache_decode",
                tag + "large" + model + alt,
                model,
                "--journal",
                "--weights",
                "--scores",
                "--steps",
                8,
                "--trials",
                3,
                "--capacity",
                4096,
                "--seed",
                48817,
                "--fetch",
            )
        print(
            shlex.join(
                [
                    "python",
                    "-m",
                    "benchmarks.field.gradients",
                    str(path / f"{tag}wide{alt}.jsonl"),
                    "--count",
                    "256",
                    "--seed",
                    "3060120",
                    "--wide",
                    "--peak",
                    "--precise-scores",
                    "--precise-trig",
                ]
            )
        )
        print(
            "# These numerical diagnostics retain failures. Run all three even when one exits nonzero."
        )
        for key in ("full", "native"):
            issue(
                "cache_decode",
                tag + key + alt,
                "neo",
                "coder",
                "--journal",
                "--impl",
                "sdpa",
                "--steps",
                24,
                "--trials",
                12,
                "--capacity",
                128,
                "--seed",
                41564,
                "--fetch",
                *(["--ordered"] if key == "native" else []),
            )
        issue(
            "cache_decode",
            tag + "cross" + alt,
            "pythia",
            "--journal",
            "--weights",
            "--scores",
            "--oracle",
            "--prompts",
            "--steps",
            12,
            "--capacity",
            128,
            "--seed",
            41564,
            "--fetch",
        )
    suite = "v" + tag.removeprefix("j")
    for mod, key in (("visible", "vis"), ("routed", "route")):
        issue(mod, suite + alt + key, "--fetch")
    for key, repeat, seed in (("learn", 12, 7313), ("hold", 16, 20339)):
        issue(
            "score_training",
            suite + key + alt,
            "--repeat",
            repeat,
            "--seed",
            seed,
            "--fetch",
        )


def collect(path, tag, views):
    suite = "v" + tag.removeprefix("j")
    result = []
    for alt in ("", "alt"):
        ref = read(path / f"{tag}seen{alt}.json")
        row = dict(
            software=ref["software"],
            transformers=ref["transformers"],
            cache={},
            model={},
            transfer={},
            regression={},
        )

        def load(name):
            data = read(path / f"{name}.json")
            assert data["software"] == ref["software"], name
            assert data.get("transformers", ref["transformers"]) == ref["transformers"]
            return data

        if views:
            panel = load(f"{tag}views{alt}")
            assert panel["views"]
            row["views"] = panel["rows"]
            meta = load(f"{tag}wide{alt}.meta")
            rows = [
                json.loads(line)
                for line in (path / f"{tag}wide{alt}.jsonl").read_text().splitlines()
            ]
            assert len(rows) == meta["samples"]
            assert all(
                x["config"]["peak"]
                and x["config"]["precise_trig"]
                and x["seed"] == meta["seed"] + j
                for j, x in enumerate(rows)
            )
            row["wide"] = dict(
                meta=meta,
                widths=sorted({x["config"]["d"] for x in rows}),
                values=sorted({x["config"]["dv"] for x in rows}),
                failures=[x for x in rows if "failure" in x],
            )
            row["large"] = {}
            for name in ("q2", "coder"):
                source = load(f"{tag}large{name}{alt}")
                assert source["journal"] and not source["prompts"]
                row["large"][name] = decode(source)
            row["diagnostics"] = {}
            for name in ("full", "native", "cross"):
                source = load(f"{tag}{name}{alt}")
                assert source["journal"]
                row["diagnostics"][name] = decode(source)
        for order in () if views else (1, 2):
            for mode in ("stage", "journal"):
                name = mode + str(order)
                data = load(f"{tag}{alt}{name}")
                assert data["reverse"] == (order == 2)
                row["cache"][name] = updates(data)
                model = load(f"{tag}lm{alt}{name}")
                assert model["journal"] == (mode == "journal")
                row["model"][name] = full_model(model)
        for group in ("fresh", "seen"):
            data = load(f"{tag}{group}{alt}")
            assert (
                data["journal"]
                and data["prompts"]
                and data["weights"]
                and data["scores"]
            )
            panel = decode(data)
            for r, source in zip(panel["rows"], data["rows"], strict=True):
                r["journal_snapshots"] = source["journal_snapshots"]
                r["journal_spans"] = source["journal_spans"]
            row["transfer"][group] = panel
        for group in ("vis", "route"):
            data = load(f"{suite}{alt}{group}")
            assert not data["implicit_fallback"]
            entries = data["rows"]
            assert all(r["passed"] for r in entries)
            row["regression"][group] = len(entries)
        regular = load(f"{tag}rollback{alt}")
        assert not regular.get("views", False)
        row["rollback"] = regular["rows"]
        row["training"] = [
            training(load(f"{suite}{key}{alt}")) for key in ("learn", "hold")
        ]
        result.append(row)
    return result


def audit(builds, views):
    assert len(builds) == 2 and len({x["software"]["torch"] for x in builds}) == 2
    assert len({x["software"]["runtime_sha256"] for x in builds}) == 1
    for build in builds:
        for rows in (
            [build["rollback"], build["views"]] if views else [build["rollback"]]
        ):
            assert [r["dtype"] for r in rows] == [
                "torch.float32",
                "torch.float16",
                "torch.bfloat16",
            ]
            for i, r in enumerate(rows):
                assert r["valid"] == r["rejected"] == 400 and r["seed"] == 30287 + i
                assert r["lengths"] == [1, 2, 3, 7, 16, 31, 63, 64, 65, 90]
                assert r["modes"]["staged"] == dict(restored=0, snapshots=0, calls=500)
                log = r["modes"]["journal"]
                assert (
                    log["restored"] == 300
                    and log["calls"] == 500
                    and log["snapshots"] >= 700
                )
        if views:
            for model in ("q2", "coder"):
                panel = build["large"][model]
                assert (
                    panel["mode"] == "scores"
                    and panel["weights"]
                    and panel["seed"] == 48817
                )
                assert panel["capacity"] == 4096 and panel["steps"] == 8
                (r,) = panel["rows"]
                assert r["passed"] and r["name"] == model and r["rejected"] == 3
                assert (
                    r["replays"] == r["exact"] == 27
                    and r["matched"] == r["predictions"] == 54
                )
                assert max(r["max_errors"]) == 0
            wide = build["wide"]
            meta = wide["meta"]
            assert meta["seed"] == 3060120 and meta["samples"] == 256
            assert (
                meta["wide"]
                and meta["peak"]
                and meta["precise_scores"]
                and meta["precise_trig"]
            )
            assert not meta["implicit_fallback"] and meta["failed"] == len(
                wide["failures"]
            )
            assert wide["widths"] == [257, 320, 384, 511, 512, 768, 1023, 1024]
            assert wide["values"] == [257, 512, 769, 1024]
            for name, mode in (
                ("full", "full"),
                ("native", "ordered"),
                ("cross", "scores"),
            ):
                data = build["diagnostics"][name]
                cross = name == "cross"
                assert data["mode"] == mode and data["oracle"] == cross
                assert data["steps"] == (12 if cross else 24)
                assert data["seed"] == 41564 and data["capacity"] == 128
                assert data["impl"] == ("eager" if cross else "sdpa")
                assert [r["name"] for r in data["rows"]] == (
                    ["pythia"] if cross else ["neo", "coder"]
                )
                for r in data["rows"]:
                    assert r["replays"] == (104 if cross else 300)
                    assert r["predictions"] == r["matched"] == (104 if cross else 600)
                    assert r["rejected"] == 3
                    if name != "full":
                        assert r["exact"] == r["replays"] and max(r["max_errors"]) == 0
                    if cross:
                        assert r["oracle_matched"] == r["predictions"]
                    error = r["oracle_error"] if cross else max(r["max_errors"])
                    assert r["passed"] == (error < r["limit"])
        assert build["regression"] == dict(vis=50, route=50)
        assert [p["repeat"] for p in build["training"]] == [12, 16]
        for group in build["training"]:
            assert [r["name"] for r in group["rows"]] == ["flanbase", "t5base", "swinb"]
            assert max(max(r["worst_relative"]) for r in group["rows"]) < 5e-4
        assert (
            set(build["cache"])
            == set(build["model"])
            == (set() if views else {"journal1", "journal2", "stage1", "stage2"})
        )
        for name, panel in build["cache"].items():
            journal = name.startswith("journal")
            assert len(panel) == 8
            for i, r in enumerate(panel):
                assert r["checks"] == 1 and r["derived"] == (i % 2 == 1)
                assert r["bytes"] == [3, 48, 128, 192][i // 2] * 1024**2
                assert r["journal_snapshots"] == (64 if journal else 0)
                assert r["partial"] == (64 if not journal and i >= 2 else 0)
                assert r["replays"] == 70 and r["rejected"] == 2
            rows = build["model"][name]
            assert [r["name"] for r in rows] == ["pythia", "small"]
            for r in rows:
                assert (
                    r["passed"]
                    and r["exact"] == r["replays"] == 51
                    and r["predictions"] == r["matched"] == 102
                )
                assert (
                    r["journal_snapshots"]
                    == r["journal_spans"]
                    == (51 if journal else 0)
                )
                assert r["partial"] == (0 if journal else 51)
        for group, models in (("fresh", FRESH), ("seen", SEEN)):
            data = build["transfer"][group]
            assert data["steps"] == 32 and data["mode"] == "scores"
            assert data["seed"] == 41564 and data["capacity"] == 128
            assert data["dtype"] == ("bfloat16" if group == "fresh" else "float32")
            assert [r["name"] for r in data["rows"]] == models
            for r in data["rows"]:
                assert (
                    r["passed"]
                    and r["replays"]
                    == r["matched"]
                    == r["predictions"]
                    == r["exact"]
                    == 264
                )
                assert (
                    r["rejected"] == 3
                    and r["journal_snapshots"] == r["journal_spans"] == 264
                    and max(r["max_errors"]) == 0
                    and r["calls"] >= 264
                )
    print(
        "Verified 6,336 prompt replays, 3,248 layer checks and",
        "9,600 view and direct rollback pairs."
        if views
        else "paired cache and decoder timings.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combine", type=Path)
    parser.add_argument("--tag")
    parser.add_argument(
        "--views",
        action="store_true",
        help="Check the later build with additional view updates, omitting timing",
    )
    parser.add_argument("--commands", type=Path)
    parser.add_argument("--alternate", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    assert __debug__
    args.tag = args.tag or ("j12" if args.views else "j9")
    args.report = args.report or (
        REPORT.with_name("views.json") if args.views else REPORT
    )
    if args.commands:
        commands(args.commands, args.tag, "alt" if args.alternate else "", args.views)
        raise SystemExit
    results = (
        collect(args.combine, args.tag, args.views)
        if args.combine
        else read(args.report)
    )
    audit(results, args.views)
    if args.combine:
        args.report.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
