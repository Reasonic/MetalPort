"""Run a long greedy control fixture without giving the worker any answer IDs."""

from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json
import os

from metalport.gguf import backend
from metalport.gguf.benchmark import digest
from metalport.gguf.engine import Engine, PLUGINS
from .verify_blocks import validate_control


def measure(
    model, root, folder, gold, *, gpu_select=False, diagnostics=None, **options
):
    control = validate_control(folder)
    n, count, *ids = map(int, (folder / "ids.txt").read_text().split())
    if control["model_sha256"] != gold["model_sha256"]:
        raise ValueError("Weights differ from reference")
    checks = [
        c
        for c in gold["checks"]
        if c["input_sha256"] == digest(ids[:n])
        and c["tokens_sha256"] == digest(ids[n:])
    ]
    if len(checks) != 1:
        raise ValueError("Need exactly one matching reference")
    expected = checks[0]
    with Engine(
        model,
        backend=root,
        context=control["context"],
        gpu_select=gpu_select,
        **options,
    ) as engine:
        row = engine.generate_ids(
            ids[:n], max_tokens=count, stop_eos=False, audit=not gpu_select
        )
        txt = hashlib.sha256(row["text"].encode()).hexdigest()
        if (
            row["tokens"] != ids[n:]
            or txt != control["sample"]["output_sha256"]
            or row["stats"]["prompt_ends"] != expected["prompt_ends"]
            or row["stats"]["cache_n"]
        ):
            raise ValueError("Answer or batch boundaries changed")
        if (
            not gpu_select
            and row["scores_sha256"] != expected["checks"]["direct"]["logits_sha256"]
        ):
            raise ValueError("Retained target scores changed")
        if options.get("predictor") == "mtp" and row["stats"]["draft_n"] == 0:
            raise ValueError("Draft plugin inactive")
        if diagnostics is not None:
            # Read only profiling records, without changing the worker's log offset.
            fd = engine._log.fileno()
            log = os.pread(fd, os.fstat(fd).st_size, 0)
            diagnostics.extend(
                line.decode()
                for line in log.splitlines()
                if line.startswith((b"MPPHASE ", b"MPTRACE "))
            )
        return dict(
            capabilities=engine.capabilities,
            gpu_selection=gpu_select,
            stats=row["stats"],
            scores_sha256=row.get("scores_sha256"),
            tokens_sha256=digest(row["tokens"]),
            output_sha256=txt,
            input_sha256=digest(row["input_ids"]),
        )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("model", "backend", "folder", "gold", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument(
        "--predictor", choices=("direct", "lookup", "mtp", "adaptive"), default="direct"
    )
    parser.add_argument("--plugin", choices=PLUGINS, default="none")
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--draft-rows", type=int, default=0)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--retain-first", action="store_true")
    parser.add_argument("--gpu-select", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    gold = json.loads(args.gold.read_text())
    if backend.model_hashes(args.model) != gold["model_sha256"]:
        raise ValueError("Wrong model weights")
    result = measure(
        args.model,
        args.backend,
        args.folder,
        gold,
        gpu_select=args.gpu_select,
        predictor=args.predictor,
        plugin=args.plugin,
        depth=args.depth,
        draft_rows=args.draft_rows,
        replay=args.replay,
        retain_first=args.retain_first,
    )
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
