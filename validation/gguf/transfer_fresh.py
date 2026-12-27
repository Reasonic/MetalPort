"""Compare Metal libraries on small models with a new worker for every sample.

compare_verifiers keeps one worker pair alive for all repeats, so its pairs
share that pair's placement. Here a process is the unit of repetition.
"""
from statistics import median
from time import perf_counter

from metalport.gguf import backend
from metalport.gguf.benchmark import digest
from metalport.gguf.engine import Engine
from .compare_verifiers import libraries
from .engine_diverse import PROMPTS as EXTRA
from .engine_transfer import PROMPTS

WORK = ("draft_n", "accepted_n", "widths", "rejections", "prompt_ends")


def sample(engine, ref, predictor, audit):
    ids, tokens, text = ref
    started = perf_counter()
    row = engine.generate_ids(ids, max_tokens=len(tokens), predictor=predictor, audit=audit)
    ms = 1000 * (perf_counter() - started)
    stats = row["stats"]
    if (row["input_ids"] != ids or row["tokens"] != tokens or row["text"] != text
            or stats["cache_n"] or stats["prompt_n"] != len(ids)
            or stats["predictor"] != predictor):
        raise ValueError("Request changed or reused state")
    return dict(ms=ms, scores=row.get("scores_sha256"), work=[stats[k] for k in WORK])


def visit(engine, refs, repeats):
    """Audit direct and proposal paths, then time proposals without the audit."""
    out = {}
    for key, ref in refs.items():
        direct = sample(engine, ref, "direct", True)
        lookup = sample(engine, ref, "lookup", True)
        if not direct["scores"] or direct["scores"] != lookup["scores"]:
            raise ValueError("Retained score drift")
        rows = [sample(engine, ref, "lookup", False) for _ in range(repeats)]
        if not lookup["work"][0] or any(r["work"] != lookup["work"] for r in rows):
            raise ValueError("Variable or inactive proposals")
        out[key] = dict(scores=direct["scores"], work=lookup["work"], ms=[r["ms"] for r in rows])
    return out


def summarize(rounds):
    """One paired difference per process pair; positive means the candidate is faster."""
    report = {}
    for key in rounds[0]["control"]:
        cells = [(r["control"][key], r["candidate"][key]) for r in rounds]
        if len({(x["scores"], str(x["work"])) for pair in cells for x in pair}) != 1:
            raise ValueError("Builds or processes disagree")
        a, b = ([median(p[i]["ms"]) for p in cells] for i in (0, 1))
        saved = [100 * (1 - y / x) for x, y in zip(a, b)]
        report[key] = dict(control_ms=median(a), candidate_ms=median(b), saved_percent=saved,
                           median_percent=median(saved), wins=sum(s > 0 for s in saved))
    return report


def measure(model, control, candidate, *, rounds=5, repeats=3):
    if rounds < 1 or repeats < 1:
        raise ValueError("Empty comparison")
    builds = libraries(control, candidate)
    texts = {"copy": PROMPTS[2], "code": EXTRA["code"]}
    refs = {k: backend._complete(model, control, "stock", t, 4096, 64) for k, t in texts.items()}
    paths, rows = dict(control=control, candidate=candidate), []
    for i in range(rounds):
        order = ("candidate", "control") if i % 2 else ("control", "candidate")
        row = {}
        for arm in order:
            with Engine(model, backend=paths[arm], context=4096) as engine:
                row[arm] = visit(engine, refs, repeats)
        rows.append(row)
    return dict(model_sha256=backend.model_hashes(model), builds=builds, context=4096,
                outputs={k: digest(r[1]) for k, r in refs.items()}, rounds=rows,
                summary=summarize(rows))
