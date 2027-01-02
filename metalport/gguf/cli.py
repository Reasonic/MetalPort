"""Explicit, local GGUF inference and paired benchmarks on Apple silicon."""

from argparse import Namespace
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from . import backend, benchmark, modes, orders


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
    from .engine import BEGINNINGS, PREDICTORS, PLUGINS, REASONING

    worker = commands.add_parser(
        "build-engine", help="Compile a persistent native worker in an existing backend"
    )
    worker.add_argument("--source", type=Path, required=True)
    worker.add_argument("--backend", type=Path, required=True)
    worker.add_argument("--variant", choices=backend.VARIANTS, default="packed")
    both = commands.add_parser(
        "install-modes", help="Combine an exact and a fast worker build in one backend"
    )
    both.add_argument("--exact", type=Path, required=True, help="Exact build")
    both.add_argument("--fast", type=Path, required=True, help="Rounded build")
    both.add_argument("--stock", type=Path, help="Official release, for --verify")
    both.add_argument("--own", type=Path, help="Build of MetalPort's own engine (validation/gguf/build_own.sh), for fast mode")
    both.add_argument("--own-models", type=Path, help="Core ML models that only MetalPort's own engine takes (Qwen4 on an M4 Max)")
    both.add_argument("--out", type=Path, required=True, help="New backend directory")
    serve = commands.add_parser("serve", help="Local text-only native chat completions")
    serve.add_argument("--port", type=int, default=8080)
    serve.add_argument("--context", type=int, default=18432)
    serve.add_argument(
        "--reasoning",
        choices=REASONING,
        default="auto",
        help="Return reasoning in its own field: auto for models that reason, split always, raw never",
    )
    serve.add_argument(
        "--shared-mb",
        type=int,
        default=0,
        help="Memory in MiB to keep the part before the first user message, which different chats share. "
        "Off by default. Only for a server that nobody else can reach. Not tested with Qwen4",
    )
    serve.add_argument(
        "--beginning",
        choices=BEGINNINGS,
        default="auto",
        help="Read the system prompt that the model's own chat template adds while nothing else runs, so that no "
        "question waits for it. auto: in fast mode, and in exact mode where the scores were shown to stay the same",
    )
    serve.add_argument(
        "--chats-mb",
        type=int,
        help="Memory in MiB for chats in fast mode, so that the next question of a chat reads only what is new. "
        "Chats stay in memory until newer ones need the place, macOS runs short of memory, the server ends or DELETE /v1/chats. "
        "0 reads every prompt in full. Without this option: for Qwen4, and on an M4 Max also for Muse Glimmer, half of what the graphics chip has left, at most 768 MiB, and 0 for other models. "
        "MetalPort's own engine counts the chats that answer as well, so it takes at least what one chat can need at this context, and says so at the start",
    )
    serve.add_argument(
        "--read-ahead",
        type=int,
        default=0,
        metavar="TOKENS",
        help="Read the last answer again before the next question of its chat comes, so many tokens at a time. For programs that send "
        "answers back without their reasoning. Another chat waits for one such piece at most. Off by default",
    )
    serve.add_argument(
        "--chats-dir",
        type=Path,
        metavar="FOLDER",
        help="Also keep the chats in files there, so that they outlive the server. The text of the chats is then on the disk. "
        "The files are not encrypted, and a backup of the folder contains the chats",
    )
    serve.add_argument("--chats-disk-mb", type=int, default=8192, help="The most MiB for these files. The oldest chats leave first. Default 8192")
    run = commands.add_parser("run", help="Generate a greedy response locally")
    test = commands.add_parser(
        "benchmark",
        help="Compare against stock with identical inputs and greedy token checks",
    )
    run.add_argument("--engine", choices=("server", "native"), default="server")
    run.add_argument("--stream", action="store_true")
    run.add_argument(
        "--stats", action="store_true", help="Write native timing data to stderr"
    )
    panel = commands.add_parser(
        "benchmark-engine", help="Compare a predictor against native direct generation"
    )
    panel.add_argument("--context", type=int, default=18432)
    panel.add_argument("--tokens", type=int, default=192)
    panel.add_argument("--repeats", type=int, default=5)
    panel.add_argument("--file", type=Path, required=True)
    panel.add_argument("--output", type=Path, required=True)
    for cmd in (run, serve, panel):
        cmd.add_argument(
            "--predictor",
            choices=[
                p
                for p in PREDICTORS
                if p != "auto" and (cmd is not panel or p != "direct")
            ],
            default="direct",
        )
        cmd.add_argument("--plugin", choices=PLUGINS, default="none")
        cmd.add_argument("--draft-model", type=Path, help="DFlash2 GGUF, for --plugin dflash2 --predictor draft")
        cmd.add_argument("--draft-sure", type=float, default=0.0, help="Stop a draft below this probability")
        cmd.add_argument("--batch", type=int, default=0, help="Prompt batch. A smaller one needs less memory")
        cmd.add_argument("--depth", type=int, choices=range(1, 16), help="Most tokens of one draft. Default 3, for dflash2 its own choice. Above 7 only with dflash2 in fast mode")
        cmd.add_argument("--gpu-select", action="store_true")
        cmd.add_argument(
            "--draft-rows",
            type=int,
            choices=(0, 16384, 32768, 65536, 131072),
            default=0,
        )
        cmd.add_argument(
            "--replay",
            action="store_true",
            help="Use a replay-enabled draft plugin build",
        )
        cmd.add_argument(
            "--retain-first",
            action="store_true",
            help="Experimentally reuse the first verified draft row with --replay",
        )
    panel.set_defaults(predictor="adaptive")
    for cmd in (run, serve):
        cmd.add_argument(
            "--mode",
            choices=(modes.AUTO, *modes.MODES),
            default="exact",
            help="fast trades identical output for speed on tested models. auto takes fast where its loss of quality was measured and is small, else exact",
        )
        cmd.add_argument(
            "--fast-engine",
            choices=modes.ENGINES,
            default=modes.AUTO,
            help="What answers in fast mode: metalport is our own engine, llama.cpp the one that exact mode always uses. auto takes our own "
            "where it was tested with this chip and model, and llama.cpp's if it does not start or stops",
        )
        cmd.add_argument(
            "--allow-untested",
            action="store_true",
            help="Let fast mode run a model without a quality test",
        )
    for cmd in (run, test, serve, panel):
        cmd.add_argument(
            "--backend",
            type=Path,
            required=True,
            help="Trusted directory created by gguf build",
        )
        cmd.add_argument(
            "--model", type=Path, required=True, help="GGUF model or its first shard"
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


def native(args):
    from .engine import Engine

    engine = Engine(
        args.model,
        backend=args.backend,
        context=args.context,
        variant=args.variant,
        predictor=args.predictor,
        depth=args.depth,
        plugin=args.plugin,
        gpu_select=args.gpu_select,
        draft_rows=args.draft_rows,
        replay=args.replay,
        retain_first=args.retain_first,
        draft_model=args.draft_model,
        draft_sure=args.draft_sure,
        batch=args.batch,
        shared_mb=getattr(args, "shared_mb", 0),
        beginning=getattr(args, "beginning", "off"),
        chats_mb=getattr(args, "chats_mb", 0),
        read_ahead=getattr(args, "read_ahead", 0),
        chats_dir=getattr(args, "chats_dir", None),
        chats_disk_mb=getattr(args, "chats_disk_mb", 8192),
        mode=getattr(args, "mode", "exact"),
        allow_untested=getattr(args, "allow_untested", False),
        fast_engine=getattr(args, "fast_engine", modes.LLAMA),
    )
    if args.action != "serve":  # the server prints them itself
        for line in engine.notices:
            print(line, file=sys.stderr, flush=True)
    return engine


def serve(args):
    from .service import serve_local

    with native(args) as engine:
        serve_local(engine, args.port, args.reasoning)


def run(args):
    text = args.file.read_text(encoding="utf-8") if args.file else args.prompt
    if getattr(args, "engine", "server") == "native":
        if args.verify and args.mode == modes.AUTO:
            args.mode = "exact"
        if args.verify and args.mode != "exact":
            raise ValueError("Only exact mode can be verified against stock")
        if args.verify and args.stream:
            raise ValueError(
                "Verification withholds the answer until completion. Disable streaming."
            )
        reference = (
            backend._complete(
                args.model, args.backend, "stock", text, args.context, args.tokens
            )
            if args.verify
            else None
        )
        with native(args) as engine:
            if args.stream:
                for piece in engine.stream(text, max_tokens=args.tokens):
                    print(piece, end="", flush=True)
                print()
            else:
                answer = engine.generate(text, max_tokens=args.tokens)
                r = engine.last_result
                if reference is not None and reference != (
                    r["input_ids"],
                    r["tokens"],
                    answer,
                ):
                    raise ValueError(
                        "Native answer differs from stock. Response withheld."
                    )
                print(answer)
            if args.stats:
                print(
                    json.dumps(
                        dict(
                            capabilities=engine.capabilities,
                            **engine.last_result["stats"],
                        )
                    ),
                    file=sys.stderr,
                )
        return
    if hasattr(args, "engine") and (
        args.predictor != "direct"
        or args.plugin != "none"
        or args.depth
        or args.gpu_select
        or args.stream
        or args.stats
        or args.replay
        or args.retain_first
        or args.draft_rows
        or args.draft_model
        or args.batch
        or args.mode == "fast"      # the server engine is always exact, so auto is right too
        or args.allow_untested
        or args.fast_engine != modes.AUTO
    ):
        raise ValueError("Select --engine native to use native execution options")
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
        if args.action == "build-engine":
            from .engine import build_engine

            print(build_engine(args.source, args.backend, variant=args.variant))
            return
        if args.action == "install-modes":
            print(modes.install(args.exact, args.fast, args.out, stock=args.stock, built_own=args.own, own_models=args.own_models))
            return
        if args.action != "build" and not args.model.is_file():
            raise ValueError("Missing model file")
        if args.action == "benchmark-engine":
            from .engine_benchmark import run as engine_benchmark

            engine_benchmark(args)
            return
        {"build": backend.build, "run": run, "benchmark": paired, "serve": serve}[
            args.action
        ](args)
    except (
        ValueError,
        KeyError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        sys.exit(f"metalport gguf: {exc}")
