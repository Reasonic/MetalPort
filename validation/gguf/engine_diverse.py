"""Cross-check structured editing, multilingual answers and code with no draft head."""

from argparse import ArgumentParser
from pathlib import Path
import json
from metalport.gguf import backend
from metalport.gguf.engine import Engine
from metalport.gguf.benchmark import digest

PROMPTS = {
    "structured": "Convert the rows to JSON objects with keys region, item and units. Output JSON only.\n"
    + "".join(
        f"{region},chairs,{i}\n"
        for i in range(24)
        for region in ("east", "west", "north", "south")
    ),
    "multilingual": "Translate these three short sentences into French, Thai and Japanese. Explain one idiom. Rain is on the way. Keep an eye on the kettle. The train leaves at noon.",
    "code": "Refactor these functions into a single Python function. Include type hints, negative inputs and tests.\n"
    + "".join(f"def scale_{i}(x):\n    return x * {i}\n\n" for i in range(48)),
}


def measure(model, backend_path):
    refs = {
        k: backend._complete(model, backend_path, "stock", text, 4096, 64)
        for k, text in PROMPTS.items()
    }
    records = {}
    with Engine(
        model, backend=backend_path, context=4096, plugin="qwen4-mtp"
    ) as engine:
        if engine.capabilities["plugin"] != "none":
            raise ValueError("Expected incompatible plugin")
        for key, (ids, output, text) in refs.items():
            rows = {}
            for mode in ("direct", "mtp", "lookup"):
                r = engine.generate_ids(
                    ids, max_tokens=64, predictor=mode, audit=True
                )
                if r["tokens"] != output or r["text"] != text:
                    raise ValueError(f"{key} {mode} stock mismatch")
                if mode == "direct":
                    expected = r["scores_sha256"]
                if r["scores_sha256"] != expected:
                    raise ValueError(f"{key} {mode} score drift")
                if mode == "mtp" and (
                    r["stats"]["predictor"] != "direct" or not r["stats"]["fallback"]
                ):
                    raise ValueError("Missing fallback")
                rows[mode] = r["stats"]
            records[key] = dict(
                input_sha256=digest(ids),
                output_sha256=digest(output),
                scores_sha256=expected,
                checks=rows,
            )
    return records


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("model", "backend", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = measure(args.model, args.backend)
    with args.output.open("x") as file:
        json.dump(result, file, indent=2)
