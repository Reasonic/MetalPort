"""Fresh paired comparisons inside one resident model. No reference in timing."""

from statistics import median
from time import perf_counter
import json
import platform
import subprocess
from . import backend
from .benchmark import digest
from .engine import Engine, WORKER


def summarize(pairs):
    if not pairs:
        raise ValueError("No measurements")
    times = {
        side: [p[side]["request_ms"] for p in pairs] for side in ("direct", "candidate")
    }
    savings = [1 - b / a for a, b in zip(*times.values())]
    delta = median(savings)
    noise = median(abs(x - delta) for x in savings)
    return dict(
        direct_ms=median(times["direct"]),
        candidate_ms=median(times["candidate"]),
        median_savings_pct=100 * delta,
        paired_mad_pct=100 * noise,
        clears_timing_gate=len(pairs) >= 5
        and delta >= 0.03
        and delta > 2 * noise
        and sum(s > 0 for s in savings) > len(pairs) / 2,
    )


def compare(engine, ids, count, mode, repeats, *, depth=None):
    if repeats < 1 or mode not in ("adaptive", "lookup", "mtp") or engine.cache_mb:
        raise ValueError("Use fresh pairs, positive repeats and a proposal source")

    def one(predictor, audit=False):
        t = perf_counter()
        row = engine.generate_ids(
            ids,
            max_tokens=count,
            predictor=predictor,
            stop_eos=False,
            audit=audit,
            **({"depth": depth} if depth is not None else {}),
        )
        elapsed = (perf_counter() - t) * 1000
        stats = row["stats"]
        if (
            stats["cache_n"]
            or stats["prompt_n"] != len(ids)
            or row["input_ids"] != ids
            or len(row["tokens"]) != count
        ):
            raise ValueError("Incomplete or cached measurement")
        return row, dict(stats, request_ms=elapsed)

    direct, _ = one("direct", not engine.gpu_select)

    def checked(method, audit=False):
        result, stats = one(method, audit)
        if any(result[k] != direct[k] for k in ("tokens", "text")):
            raise ValueError("Output drift, rejected candidate")
        return result, stats

    warm, _ = checked(mode, not engine.gpu_select)
    scores_equal = (
        None if engine.gpu_select else direct["scores_sha256"] == warm["scores_sha256"]
    )
    pairs = []
    for i in range(repeats):
        order = ["candidate", "direct"] if i % 2 else ["direct", "candidate"]
        pairs.append(
            {key: checked(mode if key == "candidate" else "direct")[1] for key in order}
        )
    active = all(p["candidate"]["draft_n"] > 0 for p in pairs)
    if depth is not None:
        active = active and all(p["candidate"]["depth"] == depth for p in pairs)
    summary = summarize(pairs)
    return dict(
        workload=direct["stats"]["workload"],
        text_sha256=digest(direct["text"]),
        eligible=active and scores_equal is True and summary["clears_timing_gate"],
        input_sha256=digest(ids),
        output_sha256=digest(direct["tokens"]),
        scores_equal=scores_equal,
        direct_scores_sha256=direct.get("scores_sha256"),
        candidate_scores_sha256=warm.get("scores_sha256"),
        active=active,
        mode=mode,
        depth=depth,
        output_n=count,
        summary=summary,
        pairs=pairs,
    )


def qualify(reports):
    """Fail closed on a single miss, insufficient coverage or mixed methods."""
    groups = {}
    for report in reports:
        groups.setdefault(report["workload"], []).append(report)
    return {
        key: rows[0]["mode"]
        for key, rows in groups.items()
        if key
        and len({r["input_sha256"] for r in rows}) >= 2
        and len({r["mode"] for r in rows}) == 1
        and all(r["eligible"] for r in rows)
    }


def qualify_depths(reports):
    """Maximize the worst paired saving across the same independent prompts."""
    groups = {}
    for row in reports:
        groups.setdefault(row["workload"], {}).setdefault(row["depth"], []).append(row)
    routes, depths = {}, {}
    for key, by_depth in groups.items():
        prompts = {r["input_sha256"] for rows in by_depth.values() for r in rows}
        candidates = []
        for depth, rows in by_depth.items():
            if {r["input_sha256"] for r in rows} != prompts or key not in qualify(rows):
                continue
            worst = min(r["summary"]["median_savings_pct"] for r in rows)
            candidates.append((worst, -depth, rows[0]["mode"]))
        if candidates:
            _, negative_depth, routes[key] = max(candidates)
            depths[key] = -negative_depth
    return routes, depths


def run(args):
    if (
        args.repeats < 1
        or args.predictor not in ("adaptive", "lookup", "mtp")
        or args.tokens < 1
        or args.context <= args.tokens
    ):
        raise ValueError("Use a positive budget, repeats and a proposal method")
    if args.output.exists():
        raise FileExistsError(args.output)
    ref = backend._complete(
        args.model,
        args.backend,
        "stock",
        args.file.read_text(),
        args.context,
        args.tokens,
    )
    with Engine(
        args.model,
        backend=args.backend,
        variant=args.variant,
        context=args.context,
        predictor=args.predictor,
        depth=args.depth,
        plugin=args.plugin,
        gpu_select=args.gpu_select,
        draft_rows=args.draft_rows,
        replay=args.replay,
        retain_first=args.retain_first,
    ) as engine:
        result = compare(engine, ref[0], len(ref[1]), args.predictor, args.repeats)
        if result["output_sha256"] != digest(ref[1]) or result["text_sha256"] != digest(
            ref[2]
        ):
            raise ValueError("Native tokens or text differ from stock")
        try:
            chip = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            chip = platform.machine()
        result.update(
            capabilities=engine.capabilities,
            model_sha256=backend.model_hashes(args.model),
            chip=chip,
            binaries=json.loads(
                (args.backend / args.variant / (WORKER + ".json")).read_text()
            ),
            config=dict(
                context=args.context,
                depth=engine.depth,
                plugin=args.plugin,
                gpu_select=args.gpu_select,
                draft_rows=args.draft_rows,
                replay=args.replay,
                retain_first=args.retain_first,
            ),
        )
        with args.output.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
        print(
            json.dumps(
                dict(
                    result["summary"],
                    active=result["active"],
                    scores_equal=result["scores_equal"],
                    eligible=result["eligible"],
                ),
                indent=2,
            )
        )
