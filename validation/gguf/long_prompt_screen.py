"""One-shot fresh prompt screening with the paired run as an exact reference."""

import argparse
import json
from pathlib import Path
import tempfile

from metalport.gguf import backend, benchmark, orders
from metalport.gguf.cli import compare


def run(args):
    pair = json.loads(args.reference.read_text())
    control = pair["runs"]["stock"]
    compare(control, pair["runs"]["packed"])
    if (
        control["lengths"] != [16384]
        or control.get("source_sha256")
        or backend.model_hashes(args.model) != pair["model_sha256"]
    ):
        raise ValueError("Expected the same weights and the 16K order-analysis run")
    panel = control["panels"][0]
    expected = panel["warmup"]
    args.cpu_ple = True
    args.context = control["context"]
    args.server = backend.check_binary(args.server.parent, stock=False)
    rows = []
    for profile in (
        "b4096+ub2048",
        "b4096+ub2048+nocp",
        "b6144+ub3072+nocp",
        "b8192+ub4096+nocp",
        "b4096+ub2048",
    ):
        with (
            tempfile.TemporaryFile() as log,
            benchmark.server(args, profile, log) as (request, _),
        ):
            prompt = orders.order_prompt(request, 16384)
            if benchmark.digest(prompt) != panel["input_sha256"]:
                raise ValueError("Prompt changed")
            row = orders.measure(request, prompt, 192)
            row["profile"] = profile
            row["exact"] = all(
                row[key] == expected[key] for key in ("tokens_sha256", "output_sha256")
            )
            rows.append(row)
            print(profile, row["prompt_tps"], row["exact"], flush=True)
    return dict(
        model_sha256=pair["model_sha256"],
        input_sha256=panel["input_sha256"],
        server_sha256=backend.sha(args.server),
        metal_sha256=benchmark.metal_hash(args.server),
        samples=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "server", "reference", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    if args.output.exists() or args.server.name != "llama-server":
        p.error("Use a fresh output path and a llama-server executable")
    report = run(args)
    with args.output.open("x") as f:
        json.dump(report, f, indent=1, allow_nan=False)
        f.write("\n")
