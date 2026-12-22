"""Explicit, local GGUF inference and paired benchmarks on Apple silicon."""

from argparse import Namespace
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from . import backend, benchmark, orders


def arguments(parser):
    commands = parser.add_subparsers(dest="action", required=True)
    build = commands.add_parser(
        "build", help="Build isolated b13044 Metal libraries from trusted local sources"
    )
    build.add_argument(
        "--source", type=Path, required=True, help="Clean llama.cpp b13044 source tree"
    )
    build.add_argument(
        "--release",
        type=Path,
        required=True,
        help="Extracted b13044 macOS arm64 release",
    )
    build.add_argument("--out", type=Path, required=True, help="New build directory")
    run = commands.add_parser("run", help="Generate a greedy response locally")
    test = commands.add_parser(
        "benchmark",
        help="Compare against stock with identical inputs and greedy token checks",
    )
    for cmd in (run, test):
        cmd.add_argument(
            "--backend",
            type=Path,
            required=True,
            help="Trusted directory created by gguf build",
        )
        cmd.add_argument(
            "--model", type=Path, required=True, help="First Qwen4 GGUF shard"
        )
        cmd.add_argument("--variant", choices=backend.VARIANTS, default="packed")
    prompt = run.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt")
    prompt.add_argument("--file", type=Path, help="Read a UTF-8 prompt from disk")
    run.add_argument("--tokens", type=int, default=512)
    run.add_argument("--context", type=int, default=18432)
    run.add_argument(
        "--verify",
        action="store_true",
        help="Run stock first and check every generated token before printing",
    )
    test.add_argument("--length", type=int, default=16384)
    test.add_argument(
        "--source-file",
        type=Path,
        help="Use a code excerpt instead of synthetic orders",
    )
    test.add_argument("--repeats", type=int, default=3)
    test.add_argument("--optimized-first", action="store_true")
    test.add_argument("--output", type=Path, required=True, help="New JSON report")


def binary(args, name):
    return backend.check_binary(args.backend / name, stock=name == "stock")


def run(args):
    text = args.file.read_text(encoding="utf-8") if args.file else args.prompt
    print(
        backend.generate(
            args.model,
            text,
            backend=args.backend,
            variant=args.variant,
            context=args.context,
            max_tokens=args.tokens,
            verify=args.verify,
        )
    )


def compare(stock, optimized):
    """Reject changed settings, incomplete samples and any output drift."""
    for k in (
        "server_sha256",
        "model",
        "profile",
        "options",
        "tokens",
        "context",
        "lengths",
        "repeats",
        "cpu_ple",
        "greedy",
    ):
        if stock[k] != optimized[k]:
            raise ValueError("Different benchmark setting " + k)
    if (
        stock["server_sha256"] != backend.SERVER
        or stock["metal_sha256"] != backend.STOCK
        or not optimized["metal_sha256"]
        or optimized["metal_sha256"] == backend.STOCK
        or stock["profile"] != backend.PROFILE
        or stock["options"] != benchmark.profile_flags(backend.PROFILE)
        or not stock["cpu_ple"]
        or not stock["greedy"]
        or stock["repeats"] < 3
        or len(stock["lengths"]) != 1
        or stock["tokens"] != 192
        or stock.get("source_sha256") != optimized.get("source_sha256")
    ):
        raise ValueError(
            "Expected stock and modified Metal builds with the same benchmark settings"
        )
    reference = None
    medians = []
    for record in (stock, optimized):
        (panel,) = record["panels"]
        if (
            record.get("followups")
            or len(panel["samples"]) != record["repeats"]
            or panel["length"] != stock["lengths"][0]
        ):
            raise ValueError("Unexpected prompt panel")
        for row in [panel["warmup"], *panel["samples"]]:
            identity = panel["input_sha256"], row["tokens_sha256"], row["output_sha256"]
            if reference is None:
                reference = identity
            if identity != reference or not all(identity):
                raise ValueError("Input, token IDs or text differ from stock")
            if (
                row["cache_n"]
                or row["draft_n"]
                or row["draft_n_accepted"]
                or row["prompt_n"] != panel["length"]
                or row["predicted_n"] != record["tokens"]
                or not 0 < row["first_s"] < row["wall_s"]
                or any(
                    not math.isfinite(row[k]) or row[k] <= 0
                    for k in (
                        "prompt_tps",
                        "decode_tps",
                        "prompt_ms",
                        "predicted_ms",
                        "wall_s",
                    )
                )
            ):
                raise ValueError("Invalid workload or timing")
        medians.append(orders.summarize(panel["samples"]))
    a, b = medians
    return dict(
        stock=a,
        optimized=b,
        prompt_speedup=b["prompt_tps"] / a["prompt_tps"],
        first_token_saved_s=a["first_s"] - b["first_s"],
        exact=True,
    )


def paired(args):
    if args.repeats < 3 or args.length <= 0:
        raise ValueError("Use at least three repeats and a positive input length")
    if args.output.exists():
        raise ValueError("Use a fresh output path")
    source = args.source_file.read_text(encoding="utf-8") if args.source_file else None
    model_sha256 = backend.model_hashes(args.model)
    names = ["stock", args.variant]
    if args.optimized_first:
        names.reverse()
    records = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name in names:
            print(name, flush=True)
            ctx = Namespace(
                server=binary(args, name),
                model=args.model,
                cpu_ple=True,
                context=args.length + 2048,
                lengths=[args.length],
                profile=backend.PROFILE,
                tokens=192,
                repeats=args.repeats,
                followups=False,
                out=Path(tmp) / (name + ".json"),
            )
            records[name] = orders.run_panel(
                ctx,
                source,
                benchmark.profile_flags(ctx.profile),
                ctx.out.with_suffix(".log"),
            )
    summary = compare(records["stock"], records[args.variant])
    report = dict(model_sha256=model_sha256, order=names, summary=summary, runs=records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps(summary, indent=2))


def main(args):
    try:
        if args.action != "build" and not args.model.is_file():
            raise ValueError("Missing model file")
        {"build": backend.build, "run": run, "benchmark": paired}[args.action](args)
    except (
        ValueError,
        KeyError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        sys.exit(f"metalport gguf: {exc}")
