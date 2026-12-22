"""Check cached speculative answers against fresh direct generation in one worker."""

from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json

from metalport.gguf import backend
from metalport.gguf.engine import Engine, WORKER
from metalport.gguf.benchmark import digest
from .verify_blocks import validate_control


def compare(result, reference, budget, *, hit, mode):
    stats = result["stats"]
    if (
        any(
            result[k] != reference[k]
            for k in ("input_ids", "scores_sha256", "tokens", "text", "finish_reason")
        )
        or not result["scores_sha256"]
    ):
        raise ValueError("Changed answer or retained scores")
    if (
        stats["predictor"] != mode
        or stats["prompt_ends"] != reference["stats"]["prompt_ends"]
        or stats["cache_n"] + stats["fresh_n"] != len(result["input_ids"])
        or bool(stats["cache_n"]) != hit
        or (hit and stats["prompt_tps"] is not None)
        or stats["cache_bytes"] > budget << 20
    ):
        raise ValueError("Unexpected reuse, route or cache accounting")
    return stats


def run(engine, ids, count, mode, budget, *, edits=True, repeat=1):
    def request(prompt, predictor, cap):
        engine.cache_mb = cap
        return engine.generate_ids(
            prompt, max_tokens=count, predictor=predictor, audit=True, stop_eos=False
        )

    if repeat < 1:
        raise ValueError("Need a positive repeat count")
    ref = request(ids, "direct", 0)
    records = []
    for _ in range(repeat):
        engine.reset()
        cold = request(ids, mode, budget)
        warm = request(ids, mode, budget)
        for result, hit in ((cold, False), (warm, True)):
            records.append(compare(result, ref, budget, hit=hit, mode=mode))
        for key in ("accepted_n", "draft_n", "widths", "rejections"):
            if cold["stats"][key] != warm["stats"][key]:
                raise ValueError("Changed proposal history")
    if not records[-1]["draft_n"]:
        raise ValueError("No proposals")
    report = dict(
        input_sha256=digest(ids),
        tokens_sha256=digest(ref["tokens"]),
        text_sha256=hashlib.sha256(ref["text"].encode()).hexdigest(),
        scores_sha256=ref["scores_sha256"],
        direct=ref["stats"],
        requests=records,
    )
    if edits:
        branch = ids[:-1] + [(ids[-1] + 1) % engine.capabilities["vocab"]]
        edited = request(branch, mode, budget)
        expected = request(branch, "direct", 0)
        report["edit"] = compare(edited, expected, budget, hit=True, mode=mode)
        report["edit_scores_sha256"] = edited["scores_sha256"]
    return report


def audit_isolation(engine, ids, expected):
    """Switch sources and budgets without reloading the model."""
    records = []

    def generate(mode, budget, hit, prompt=ids):
        engine.cache_mb = budget
        result = engine.generate_ids(
            prompt, max_tokens=32, predictor=mode, audit=True, stop_eos=False
        )
        stats = result["stats"]
        if (
            stats["predictor"] != mode
            or bool(stats["cache_n"]) != hit
            or stats["cache_bytes"] > budget << 20
        ):
            raise ValueError("Wrong cache use during source or budget change")
        records.append(
            dict(
                mode=mode,
                budget_mb=budget,
                scores_sha256=result["scores_sha256"],
                stats=stats,
            )
        )
        return result["tokens"], result["scores_sha256"], result["text"]

    engine.reset()
    ref = generate("direct", 512, False)
    if ref[0] != expected[:32]:
        raise ValueError("Direct answer drift")
    for mode, budget, hit in (
        ("lookup", 512, True),
        ("mtp", 512, False),
        ("mtp", 512, True),
        ("direct", 512, True),
        ("mtp", 1, False),
        ("mtp", 1, False),
        ("mtp", 512, False),
    ):
        if generate(mode, budget, hit) != ref:
            raise ValueError("Changed answer after switching sources or budget")
    engine.reset()
    if generate("mtp", 512, False) != ref:
        raise ValueError("Changed answer after reset")
    tiny = generate("direct", 0, False, ids[:4])
    for _ in range(2):
        if generate("mtp", 512, False, ids[:4]) != tiny:
            raise ValueError("Changed single-batch answer")
    return records


def measure(model, root, folder=None, repeat=1):
    weights = backend.model_hashes(model)
    options = {}
    context = 8192
    if folder:
        control = validate_control(folder)
        if control["model_sha256"] != weights:
            raise ValueError("Unexpected model")
        n, count, *data = map(int, (folder / "ids.txt").read_text().split())
        context = control["context"]
        options = dict(plugin="qwen4-mtp", draft_rows=65536, replay=True)
    with Engine(model, backend=root, context=context, depth=3, **options) as engine:
        if folder:
            report = run(
                engine, data[:n], count, "mtp", 1024, edits=n <= 4096, repeat=repeat
            )
            if (
                report["tokens_sha256"] != digest(data[n:])
                or report["text_sha256"] != control["sample"]["output_sha256"]
            ):
                raise ValueError("Stock answer mismatch")
            if n == 4096 and count >= 32:
                report["isolation"] = audit_isolation(engine, data[:n], data[n:])
        else:
            # Use a new structured task with an editable ending and a repeated tool call.
            text = (
                "Copy these calls verbatim.\n"
                + '{"tool":"weather","city":"Rome","units":"C"}\n' * 330
            )
            engine.generate(text, max_tokens=1)
            ids = engine.last_result["input_ids"][:4608]
            report = run(engine, ids, 64, "lookup", 512, repeat=repeat)
        return dict(
            model_sha256=weights,
            manifest=json.loads((root / "packed" / (WORKER + ".json")).read_text()),
            capabilities=engine.capabilities,
            context=context,
            results=report,
        )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("model", "backend", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument(
        "--folder", type=Path, help="Qwen4 stock control fixture for plugin checks"
    )
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if args.output.exists() or args.repeat < 1:
        parser.error("Choose a new output and positive repeat count")
    result = measure(args.model, args.backend, args.folder, args.repeat)
    with args.output.open("x") as file:
        json.dump(result, file, indent=2)
