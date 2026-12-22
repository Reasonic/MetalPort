"""Audit paired fresh requests with only the b13044 Metal library changed."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from metalport.gguf import backend
from metalport.gguf.build_moe import LIBRARY
from metalport.gguf.engine import LIBS, PLUGINS, WORKER

from .compare_verifiers import libraries
from .engine_fixture import measure

METAL = "libggml-metal.1.dylib"
WORK = (
    "prompt_n",
    "prompt_ends",
    "predicted_n",
    "cache_n",
    "predictor",
    "draft_n",
    "accepted_n",
    "rejections",
    "widths",
)
DIGESTS = ("input_sha256", "output_sha256", "tokens_sha256", "scores_sha256")


def isolate(control, candidate, root):
    """Stage trusted local builds without mixing independently linked llama runtimes."""
    for base in (control, candidate):
        lib = base / "packed"
        backend.check_binary(lib, stock=False)
        recorded = json.loads((lib / (WORKER + ".json")).read_text())
        if recorded != {k: backend.sha(lib / k) for k in (*LIBS, WORKER)}:
            raise ValueError("Engine manifest mismatch")
    dest = root / "packed"
    # Dereference symlinks when copying so all writes stay inside the temporary directory.
    shutil.copytree(
        control / "packed", dest, ignore=shutil.ignore_patterns("libggml-metal*.dylib")
    )
    (dest / METAL).symlink_to(LIBRARY)
    (dest / "libggml-metal.dylib").symlink_to(METAL)
    shutil.copy2(candidate / "packed" / LIBRARY, dest / LIBRARY)
    manifest = dest / (WORKER + ".json")
    hashes = json.loads(manifest.read_text())
    hashes[METAL] = backend.sha(dest / METAL)
    manifest.write_text(json.dumps(hashes, sort_keys=True))
    backend.check_binary(dest, stock=False)
    return libraries(control, root)


def check_pair(control, candidate):
    for field in DIGESTS:
        if not control[field] or control[field] != candidate[field]:
            raise ValueError(f"Changed {field}")
    if control["stats"]["cache_n"] or any(
        control["stats"][k] != candidate["stats"][k] for k in WORK
    ):
        raise ValueError("Changed prompt, cache or proposal work")


def compare(model, control, candidate, gold, fixtures, repeats=1, **options):
    if not fixtures or repeats < 1:
        raise ValueError("Need fixtures and at least one pair per fixture")
    if backend.model_hashes(model) != gold["model_sha256"]:
        raise ValueError("Weights differ from reference")
    pairs = []
    with TemporaryDirectory() as tmp:
        isolated = Path(tmp)
        manifests = isolate(control, candidate, isolated)
        builds = {"control": control, "candidate": isolated}
        for trial in range(repeats):
            for i, folder in enumerate(fixtures):
                order = list(builds)
                if (i + trial) % 2:
                    order.reverse()
                # One worker at a time so only one model needs to fit.
                runs = {
                    k: measure(model, builds[k], folder, gold, **options) for k in order
                }
                check_pair(**runs)
                pairs.append(dict(order=order, runs=runs))
    return dict(manifests=manifests, model_sha256=gold["model_sha256"], pairs=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "control", "candidate", "gold", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--fixture", dest="fixtures", action="append", type=Path, required=True
    )
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--predictor", choices=("direct", "mtp", "lookup", "adaptive"), default="direct"
    )
    parser.add_argument("--plugin", choices=PLUGINS, default="none")
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--draft-rows", type=int, default=0)
    parser.add_argument("--replay", action="store_true")
    args = vars(parser.parse_args())
    output = args.pop("output")
    if output.exists():
        parser.error("Use a fresh output path")
    args["gold"] = json.loads(args["gold"].read_text())
    result = compare(**args)
    with output.open("x") as f:
        json.dump(result, f, indent=2)
