"""Aggregate four-token expert overlap. Do not retain routes or trace timings."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from .draft_report import check
from .verify_selected_report import server_count


def summarize(log, graphs):
    samples = defaultdict(set)
    distinct = Counter()
    pairs = 0
    for line in log.splitlines():
        if "MP_ROUTES" not in line:
            continue
        tag, graph, node, *values = line.split()
        graph, node = int(graph), int(node)
        ids = list(map(int, values))
        if (
            tag != "MP_ROUTES"
            or node <= 0
            or node in samples[graph]
            or len(ids) != 32
            or any(not 0 <= x < 256 for x in ids)
            or any(len(set(ids[i : i + 8])) != 8 for i in range(0, 32, 8))
        ):
            raise ValueError("Invalid route IDs or duplicate layer")
        samples[graph].add(node)
        counts = Counter(ids)
        distinct[len(counts)] += 1
        pairs += sum(n // 2 for n in counts.values())
    if (
        not samples
        or set(samples) != set(range(1, graphs + 1, 5))
        or any(len(nodes) != 40 or nodes != samples[1] for nodes in samples.values())
    ):
        raise ValueError("Missing graph or layer coverage")
    total = sum(distinct.values())
    mean = sum(key * value for key, value in distinct.items()) / total
    return dict(
        graphs=graphs,
        sampled_graphs=len(samples),
        layers_sampled=total,
        distinct_histogram=dict(sorted(distinct.items())),
        mean_distinct=mean,
        mean_pairs=pairs / total,
        repeated_fraction=1 - mean / 32,
        pair_fraction=pairs / (total * 32),
    )


def report(path):
    row = json.loads(path.read_text())
    check(row, row)
    log = path.with_suffix(".server.log").read_text()
    calls = server_count(row, log)
    if set(calls) != {"4"} or "MP_ROUTES" in log.split("new prompt,")[0]:
        raise ValueError("Unexpected trace shape or warmup")
    return {
        **{
            k: row[k]
            for k in (
                "model_sha256",
                "input_sha256",
                "server_sha256",
                "metal_sha256",
                "buffer_size_warning",
                "profile",
                "draft_rows_requested",
            )
        },
        **{
            k: row["sample"][k]
            for k in (
                "prompt_n",
                "predicted_n",
                "tokens_sha256",
                "output_sha256",
                "draft_n",
                "draft_n_accepted",
            )
        },
        **summarize(log, calls["4"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()
    rows = [report(path) for path in args.inputs]
    with args.out.open("x") as f:
        json.dump(rows, f, indent=2)
        f.write("\n")
