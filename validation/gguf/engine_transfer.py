"""Calibrate on two prompts. Measure a new copy task and unrelated free prose."""

from argparse import ArgumentParser
from pathlib import Path
import json

from metalport.gguf import backend
from metalport.gguf.engine import Engine, WORKER
from metalport.gguf.benchmark import digest
from metalport.gguf.engine_benchmark import compare

PROMPTS = [
    "Copy the following exactly and keep the punctuation. " + line * 56
    for line in (
        "red apple, white grape, blue sky; ",
        "black cat, brown dog, green tree; ",
        "hot soup, cold milk, sweet tea; ",
    )
] + [
    "A gardener has six small pots of herbs, a narrow balcony facing east, and a watering can. Write a friendly paragraph explaining what to do during a week away."
]


def measure(model, root, context=4096, tokens=64):
    refs = [
        backend._complete(model, root, "stock", text, context, tokens)
        for text in PROMPTS
    ]
    with Engine(model, backend=root, context=context, predictor="auto") as engine:
        if engine.capabilities["plugin"] != "none":
            raise ValueError("Expected a model-neutral run")
        training = engine.calibrate([r[0] for r in refs[:2]], max_tokens=tokens)
        for result, ref in zip(training, refs):
            if (
                len(ref[1]) != tokens
                or result["output_sha256"] != digest(ref[1])
                or result["text_sha256"] != digest(ref[2])
            ):
                raise ValueError("Calibration differs from stock or ended early")
        tests = []
        for ids, out, text in refs[2:]:
            direct = engine.generate_ids(
                ids, max_tokens=len(out), audit=True, predictor="direct"
            )
            selected = engine.generate_ids(ids, max_tokens=len(out), audit=True)
            if (
                selected["tokens"] != out
                or selected["text"] != text
                or direct["tokens"] != out
                or selected["scores_sha256"] != direct["scores_sha256"]
            ):
                raise ValueError("Held-out automatic prediction drifted")
            trial = compare(engine, ids, len(out), "lookup", 5)
            tests.append(dict(selected=selected["stats"], lookup=trial))
        return dict(
            context=context,
            tokens=tokens,
            model_sha256=backend.model_hashes(model),
            capabilities=engine.capabilities,
            calibration=training,
            routes=engine.routes,
            tests=tests,
            binaries=json.loads((root / "packed" / (WORKER + ".json")).read_text()),
        )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("model", "backend", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    record = measure(args.model, args.backend)
    with args.output.open("x") as file:
        json.dump(record, file, indent=2, allow_nan=False)
    print(record["routes"])
