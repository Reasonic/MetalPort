import argparse
import json
import sys
from pathlib import Path
from .audit import audit


def main(argv=None):
    p = argparse.ArgumentParser(description="Inspect or run PyTorch inference code on one device")
    commands = p.add_subparsers(dest="command_name", required=True)
    for mode, help_text in (("audit", "Inspect source without importing it"),
                            ("diff", "Print proposed source changes"),
                            ("prepare", "Plan in-memory routes and flag dependencies for review")):
        cmd = commands.add_parser(mode, help=help_text)
        cmd.add_argument("path")
        cmd.add_argument("--json", action="store_true", help="Machine-readable findings")
        cmd.add_argument("--strict", action="store_true", help="Fail on unresolved findings or zero scanned files")
    from .gguf import cli as gguf
    gguf.arguments(commands.add_parser("gguf", help="Build, run and compare the optional Qwen4 Metal backend"))
    from . import benchmark
    benchmark.arguments(commands.add_parser("benchmark", help="Benchmark local inference and print a shareable summary"))
    cmd = commands.add_parser("run", help="Execute a trusted inference script with in-memory CUDA compatibility")
    cmd.add_argument("--device", choices=("mps","cpu"), default="mps")
    cmd.add_argument("--exact-fp32-inputs", action="store_true",
                     help="Allow exactly representable NumPy double inputs on MPS as FP32")
    cmd.add_argument("--placement", choices=("dynamic","source"), default="dynamic",
                     help="Intercept all PyTorch operations or only placement sites in project source")
    cmd.add_argument("--tune-metal", action="store_true",
                     help="Test optional Metal kernels for accuracy and latency per input signature")
    cmd.add_argument("--native-streams", action="store_true",
                     help="Use native MPS queues on the verified PyTorch revision")
    cmd.add_argument("--compiler", action="store_true",
                     help="Compile supported trusted CUDA and FlexAttention sources to Metal")
    cmd.add_argument("--pack-linear", action="store_true",
                     help="Cache BF16-exact FP32 weights for repeated MPS projections of 1, 2, 4 or 8 vectors")
    cmd.add_argument("--reserve-kv", action="store_true",
                     help="Reuse append-only Transformers cache storage on MPS (requires --compiler)")
    cmd.add_argument("--transformers-fp32", action="store_true",
                     help="Load supported half-precision Transformers FlashAttention models in FP32 (requires --compiler)")
    cmd.add_argument("--triton-exports", type=Path,
                     help="Trusted JSON list from the upstream Triton exporter (requires --compiler)")
    cmd.add_argument("--triton-blocks", action="store_true",
                     help="Run supported Triton tile operations through MPS (requires --compiler)")
    cmd.add_argument("--triton-worker", type=Path,
                     help="Trusted local executable for Triton JIT specialization (requires --compiler)")
    cmd.add_argument("--root", help="Project import root (default is the script directory)")
    cmd.add_argument("--report", type=Path, help="Create a JSON record of routes and calls")
    cmd.add_argument("path")
    cmd.add_argument("arguments", nargs=argparse.REMAINDER, help="Arguments passed to the script")
    args = p.parse_args(argv)
    if args.command_name == "gguf":
        return gguf.main(args)
    if args.command_name == "benchmark":
        import os
        import subprocess
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]="0"
        try:
            benchmark.run(args)
        except (OSError, ValueError, RuntimeError, ImportError, subprocess.CalledProcessError) as error:
            p.exit(1, f"metalport benchmark: {error}\n")
        return
    if args.command_name == "run":
        from .compat import run_script
        from .runtime import Unsupported
        if args.report and args.report.exists():
            p.error("Choose a new --report file")
        if args.reserve_kv and not args.compiler:
            p.error("--reserve-kv requires --compiler")
        if args.transformers_fp32 and not args.compiler:
            p.error("--transformers-fp32 requires --compiler")
        if (args.triton_exports or args.triton_worker or args.triton_blocks) and not args.compiler:
            p.error("Triton compiler options require --compiler")
        if args.compiler and args.device!="mps":
            p.error("--compiler requires MPS")
        try:
            from contextlib import nullcontext
            compiler = nullcontext()
            if args.compiler:
                from .compiler import use_compiler
                artifacts = json.loads(args.triton_exports.read_text()) if args.triton_exports else []
                if not isinstance(artifacts,list):
                    raise ValueError("Expected a list of trusted Triton exports")
                worker = [str(args.triton_worker.resolve(strict=True))] if args.triton_worker else None
                compiler = use_compiler(*artifacts,triton_command=worker,triton_blocks=args.triton_blocks,
                                        transformers_fp32=args.transformers_fp32,
                                        reserve_kv=args.reserve_kv)
            with compiler:
                record = run_script(args.path, args.arguments, args.device, args.root,
                                    placement=args.placement, tune_metal=args.tune_metal,
                                    exact_fp32_inputs=args.exact_fp32_inputs, native_streams=args.native_streams,
                                    pack_linear=args.pack_linear)
            if args.report:
                with args.report.open("x", encoding="utf-8") as output:
                    json.dump(record, output, indent=2)
                    output.write("\n")
        except (Unsupported, ImportError, OSError, SyntaxError, ValueError, RuntimeError) as error:
            p.exit(1, f"metalport run: {error}\n")
        return
    try:
        if args.command_name == "prepare":
            from .compat import prepare
            report = prepare(args.path)
        else:
            report, patch = audit(args.path)
    except OSError as error:
        p.error(str(error))
    if args.command_name == "diff":
        print(patch, end="")
        print(f'{len(report["findings"])} findings. Review the full audit before use.', file=sys.stderr)
    elif args.json:
        print(json.dumps(report, indent=2))
    else:
        for row in report["findings"]:
            print(f'{row["file"]}:{row["line"] or "-"} [{row["kind"]}] {row["action"]}')
        if args.command_name == "prepare":
            print(f'{report["files_checked"]} files, {report["review_count"]} findings need review. Static plan only.')
        else:
            print(f'{report["files_checked"]} files, {len(report["findings"])} findings. Static hints only.')
    if args.strict and (report.get("review_count", len(report["findings"])) or not report["files_checked"]):
        sys.exit(1)


if __name__ == "__main__":
    main()
