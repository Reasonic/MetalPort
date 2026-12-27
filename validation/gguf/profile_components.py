"""Report synchronized GPU intervals separately from uninstrumented throughput."""

import argparse
from collections import Counter
import json
from pathlib import Path

from metalport.gguf import backend
from metalport.gguf.engine import PLUGINS, WORKER
from .engine_fixture import measure
from .verify_phase_report import summarize


def component(label):
    if label.startswith("projection "):
        return "dense"
    if label == "MUL_MAT_ID":
        return "experts"
    if label == "FLASH_ATTN_EXT":
        return "attention"
    if label in ("GATED_DELTA_NET", "SSM_CONV"):
        return "recurrent"
    if label in ("LIGHTNING_INDEXER", "TOP_K_MASK"):
        return "sparse_index"
    return "other"


def report(lines):
    # Preserve intervals with fused or adjacent operators in the category
    # totals, but also expose the conservative standalone dense subtotal.
    lines = list(lines)
    validated = summarize(lines)
    standalone = Counter()
    for line in lines:
        if line.startswith("MPTRACE "):
            _, graph, _, _, _, _, ops, _, ms = line.split()
            if ops == "MUL_MAT":
                standalone[int(graph)] += float(ms)
    phases = {}
    for name, phase in validated.items():
        samples = []
        for graph in phase["graphs"]:
            groups = Counter()
            for op, ms in graph["ms"].items():
                groups[component(op)] += ms
            if not graph["total_ms"] > 0:
                raise ValueError("No timed GPU work")
            samples.append(
                dict(
                    graph=graph["graph"],
                    nodes=graph["nodes"],
                    intervals=sum(graph["counts"].values()),
                    ms=graph["total_ms"],
                    components_ms=dict(groups),
                    standalone_dense_ms=standalone[graph["graph"]],
                )
            )
        times = Counter()
        for op, ms in phase["mean_ms"].items():
            times[component(op)] += ms
        total = phase["mean_total_ms"]
        phases[name] = dict(
            samples=samples,
            mean_ms=total,
            standalone_dense_ms=sum(g["standalone_dense_ms"] for g in samples)
            / len(samples),
            components_ms=dict(times.most_common()),
            percent={k: 100 * v / total for k, v in times.most_common()},
            operations_ms=phase["mean_ms"],
        )
    return phases


def profile(model, root, folder, gold, **options):
    if backend.model_hashes(model) != gold["model_sha256"]:
        raise ValueError("Weights differ from reference")
    lines = []
    audit = measure(model, root, folder, gold, diagnostics=lines, **options)
    return dict(
        manifest=json.loads((root / "packed" / (WORKER + ".json")).read_text()),
        model_sha256=gold["model_sha256"],
        audit=audit,
        phases=report(lines),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "root", "folder", "gold", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument(
        "--predictor", choices=("direct", "lookup", "mtp", "adaptive"), default="direct"
    )
    p.add_argument("--plugin", choices=PLUGINS, default="none")
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--draft-rows", type=int, default=0)
    p.add_argument("--replay", action="store_true")
    args = vars(p.parse_args())
    output = args.pop("output")
    if output.exists():
        p.error("Use a fresh output path")
    args["gold"] = json.loads(args["gold"].read_text())
    data = profile(**args)
    with output.open("x") as f:
        json.dump(data, f, indent=2)
