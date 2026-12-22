"""Calibrate lookup depth on two requests and audit a different request and prose."""

from argparse import ArgumentParser
import json
from pathlib import Path

from metalport.gguf import backend
from metalport.gguf.engine import Engine, WORKER
from metalport.gguf.benchmark import digest
from .engine_transfer import PROMPTS


def measure(model, root):
    with Engine(model, backend=root, context=4096, depth=7, predictor="auto") as engine:
        inputs = []
        for prompt in PROMPTS:
            engine.generate(prompt, max_tokens=1, predictor="direct")
            inputs.append(engine.last_result["input_ids"])
        reports = engine.calibrate(inputs[:2], max_tokens=64, depths=(3, 7))
        trials = []
        for ids in inputs[2:]:

            def run(mode):
                return engine.generate_ids(
                    ids, max_tokens=64, predictor=mode, audit=True, stop_eos=False
                )

            direct = run("direct")
            chosen = run("auto")
            stats = chosen["stats"]
            if any(chosen[k] != direct[k] for k in ("tokens", "text", "scores_sha256")):
                raise ValueError("Held-out output drift")
            if stats["depth"] != engine.route_depths.get(stats["workload"], 0):
                raise ValueError("Wrong depth")
            trials.append(
                dict(
                    input_sha256=digest(ids),
                    output_sha256=digest(direct["tokens"]),
                    scores_sha256=direct["scores_sha256"],
                    stats=stats,
                )
            )
        routes = engine.route_depths
        engine.reset()
        if engine.routes or engine.route_depths:
            raise ValueError("Calibration survived a reset")
        return dict(
            weights=backend.model_hashes(model),
            manifest=json.loads((root / "packed" / (WORKER + ".json")).read_text()),
            capabilities=engine.capabilities,
            routes=routes,
            calibration=[
                {k: v for k, v in r.items() if k != "pairs"}
                | {
                    "times_ms": [
                        [p["direct"]["request_ms"], p["candidate"]["request_ms"]]
                        for p in r["pairs"]
                    ]
                }
                for r in reports
            ],
            held_out=trials,
        )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("model", "backend", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    row = measure(args.model, args.backend)
    with args.output.open("x") as f:
        json.dump(row, f, indent=2)
