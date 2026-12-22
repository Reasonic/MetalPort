"""Compare verification libraries on small models that fit in memory twice."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from metalport.gguf import backend
from metalport.gguf.benchmark import digest
from metalport.gguf.engine import Engine, WORKER
from metalport.gguf.engine_benchmark import summarize
from .engine_transfer import PROMPTS
from .engine_diverse import PROMPTS as EXTRA


def libraries(control, candidate):
    records = [
        json.loads((root / "packed" / (WORKER + ".json")).read_text())
        for root in (control, candidate)
    ]
    changes = {
        k
        for k in set(records[0]) | set(records[1])
        if records[0].get(k) != records[1].get(k)
    }
    if changes != {"libggml-metal.1.dylib"}:
        raise ValueError("Only the Metal library may differ")
    return dict(control=records[0], candidate=records[1])


def trial(control, candidate, ref, repeats=5):
    ids, tokens, text = ref
    if repeats < 1 or not tokens or not ids:
        raise ValueError("Empty comparison")

    def run(worker, predictor, audit):
        started = perf_counter()
        row = worker.generate_ids(
            ids, max_tokens=len(tokens), predictor=predictor, audit=audit
        )
        ms = 1000 * (perf_counter() - started)
        stats = row["stats"]
        if (
            row["input_ids"] != ids
            or row["tokens"] != tokens
            or row["text"] != text
            or stats["cache_n"]
            or stats["prompt_n"] != len(ids)
            or stats["predictor"] != predictor
        ):
            raise ValueError("Request changed or reused state")
        return row.get("scores_sha256"), dict(stats, request_ms=ms)

    expected, _ = run(control, "direct", True)
    if not expected:
        raise ValueError("Missing direct score audit")
    reference = None

    def checked(worker, audit=False):
        nonlocal reference
        scores, stats = run(worker, "lookup", audit)
        if audit and expected != scores:
            raise ValueError("Retained score drift")
        work = [
            stats[k]
            for k in ("draft_n", "accepted_n", "widths", "rejections", "prompt_ends")
        ]
        if reference is None:
            reference = work
        if not work[0] or work != reference:
            raise ValueError("Variable or inactive proposals")
        return stats

    workers = {"control": control, "candidate": candidate}
    for worker in workers.values():
        checked(worker, True)
    pairs = []
    for i in range(repeats):
        order = ("candidate", "control") if i % 2 else ("control", "candidate")
        pairs.append({key: checked(workers[key]) for key in order})
    summary = summarize(
        [dict(direct=p["control"], candidate=p["candidate"]) for p in pairs]
    )
    summary["control_ms"] = summary.pop("direct_ms")
    return dict(
        input_sha256=digest(ids),
        output_sha256=digest(tokens),
        text_sha256=digest(text),
        scores_sha256=expected,
        pairs=pairs,
        summary=summary,
    )


def measure(model, control, candidate, repeats=5):
    builds = libraries(control, candidate)
    samples = {"copy": PROMPTS[2], "code": EXTRA["code"]}
    refs = {
        k: backend._complete(model, control, "stock", text, 4096, 64)
        for k, text in samples.items()
    }
    with (
        Engine(model, backend=control, context=4096) as base,
        Engine(model, backend=candidate, context=4096) as alt,
    ):
        cases = {k: trial(base, alt, ref, repeats) for k, ref in refs.items()}
    return dict(
        model_sha256=backend.model_hashes(model),
        builds=builds,
        context=4096,
        cases=cases,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("control", "candidate", "model", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = measure(args.model, args.control, args.candidate, args.repeats)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
