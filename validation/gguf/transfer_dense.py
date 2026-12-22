"""Run fixed-length prompts on local transfer models and compare all output IDs."""

import argparse
import json
import tempfile
from pathlib import Path

from metalport.gguf import backend, benchmark, orders


def transfer(model, servers):
    panels = {}
    expected = {}
    for name, exe in servers.items():
        args = argparse.Namespace(model=model, server=exe, cpu_ple=False, context=3072)
        speculative = name.endswith("+ngram")
        profile = backend.PROFILE + ("+ngram" if speculative else "")
        with (
            tempfile.TemporaryFile() as log,
            benchmark.server(args, profile, log) as (request, _),
        ):
            panel = {}
            for length in (512, 2048):
                ids = orders.order_prompt(request, length)
                rows = [
                    orders.measure(request, ids, 64, speculative=speculative)
                    for i in range(4)
                ]
                identity = benchmark.digest(ids)
                reference = expected.setdefault(
                    length,
                    (identity, rows[0]["tokens_sha256"], rows[0]["output_sha256"]),
                )
                exact = all(
                    (identity, r["tokens_sha256"], r["output_sha256"]) == reference
                    for r in rows
                )
                panel[length] = dict(
                    input_sha256=identity,
                    exact=exact,
                    median=orders.summarize(rows[1:]),
                    warmup=rows[0],
                    samples=rows[1:],
                )
                print(
                    name,
                    length,
                    round(panel[length]["median"]["prompt_tps"], 2),
                    exact,
                    flush=True,
                )
            log.seek(0)
            replay = "rs_seq replay" in log.read().decode(errors="replace")
            panels[name] = dict(
                profile=profile,
                replay=replay,
                metal_sha256=benchmark.metal_hash(exe),
                panels=panel,
            )
    return dict(model_sha256=backend.sha(model), builds=panels)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "stock", "build", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("variants", nargs="+")
    p.add_argument("--require-replay", action="store_true")
    a = p.parse_args()
    servers = {"stock": backend.check_binary(a.stock, stock=True)}
    for mode in a.variants:
        servers[mode] = backend.check_binary(
            a.build / mode.removesuffix("+ngram"), stock=False
        )
    with a.output.open("x") as stream:
        result = transfer(a.model, servers)
        json.dump(result, stream, indent=1, allow_nan=False)
        stream.write("\n")
    for name, build in result["builds"].items():
        if a.require_replay and name != "stock" and not build["replay"]:
            p.error(f"{name} did not activate recurrent replay")
        if not all(panel["exact"] for panel in build["panels"].values()):
            p.error(f"{name} differed from stock")
